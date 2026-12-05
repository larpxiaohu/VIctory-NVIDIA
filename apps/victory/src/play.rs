//! `victory play`, and `victory` started with no command at all (a double
//! click): the title with the settings this fork plays with, so that the
//! program alone, put beside the title's `game_scarlett_master.exe`, is all
//! there is to start. What `scripts\play-foxhound.ps1` does, built in.
//!
//! Nothing is written beside the program or into the title's folder: the
//! settings the F1 menu saves (`victory-settings.txt`), the logs and NVIDIA's
//! files are kept under `%LOCALAPPDATA%\victory`, where the caches and the
//! saves already are.
//!
//! NVIDIA's DLSS and frame generation files are NVIDIA's and are not part of
//! this program. Where they are missing, the first start asks once whether to
//! fetch them from NVIDIA's own GitHub (`victory get-dlss` does it later);
//! without them the title runs with its own upscaling.
//!
//! AMD's FSR 3 frame generation files are AMD's, likewise: on a card without
//! DLSS Frame Generation (or with FSR 3 chosen in F1) the first start asks
//! once whether to fetch them from AMD's own GitHub (`victory get-fsr`).
//!
//! The one thing that goes beside the program: on a PC whose Direct3D 12 runs
//! no shader model 6.6 (Windows 10's own stops at 6.5), Microsoft's newer
//! runtime, `D3D12\D3D12Core.dll` from Microsoft's NuGet package, after asking
//! (`victory get-d3d12`). Windows loads it only from there (main.rs).
//!
//! MFG Unlocker, someone else's mod that unlocks DLSS Frame Generation on RTX
//! 20 and 30 cards, is an option (F1, MFG UNLOCKER; off by default, asked once
//! on such a card): on, it is fetched from its author's GitHub release into
//! `%LOCALAPPDATA%\victory\mfg-unlocker` and loaded by this program at the
//! start (`victory get-mfg` fetches it by hand). It writes its own logs and
//! settings beside the program.

use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// The title's executable, looked for beside this program.
const GAME: &str = "game_scarlett_master.exe";

/// `scripts\get-nvidia-sdks.ps1`, run by Windows PowerShell.
const FETCH: &str = include_str!("../../../scripts/get-nvidia-sdks.ps1");

/// `scripts\get-nvidia-vfg.ps1`, run by Windows PowerShell.
const FETCH_VFG: &str = include_str!("../../../scripts/get-nvidia-vfg.ps1");

/// Official NVIDIA runtime DLLs required for optional NVIDIA VFG frame generation.
const VFG_FILES: [&str; 5] = [
    "cudart64_12.dll",
    "NVCVImage.dll",
    "nvngxruntime.dll",
    "NVVideoEffects.dll",
    "nvVFXVideoFrameGeneration.dll",
];

/// `scripts\get-amd-fsr.ps1`, run by Windows PowerShell.
const FETCH_FSR: &str = include_str!("../../../scripts/get-amd-fsr.ps1");

/// `scripts\get-d3d12.ps1`, run by Windows PowerShell.
const FETCH_D3D12: &str = include_str!("../../../scripts/get-d3d12.ps1");

/// The two AMD files FSR 3 / FSR 4 frame generation loads.
const FSR_FILES: [&str; 2] = ["amd_fidelityfx_loader_dx12.dll", "amd_fidelityfx_framegeneration_dx12.dll"];

/// The AMD PC upscaler DLL (FidelityFX SDK 2.x, used for FSR 4 / FSR 3.1;
/// Darner PR #53 `5345be7`, GPL-3.0-or-later).
const FSR_UPSCALER_FILE: &str = "amd_fidelityfx_upscaler_dx12.dll";

/// The breakable glass's alpha prepass pixel shader, left out on AMD cards
/// (Darner `8796899`, GPL-3.0-or-later; `VICTORY_AMD_GLASS_PREPASS=1` keeps it).
const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

/// The settings the title is started with (`scripts\play-foxhound.ps1` has
/// the same, with what each is for).
pub(crate) const SETTINGS: &[(&str, &str)] = &[
    // Submission and copy machinery
    ("VICTORY_THIN", "1"),
    ("VICTORY_JOIN_PARTS", "8"),
    ("VICTORY_RELAY", "2"),
    ("VICTORY_RELAY_COPY", "1"),
    ("VICTORY_WIDE_BACK", "1"),
    ("VICTORY_CARD_REHASH_RUNS", "1"),
    ("VICTORY_JOIN_COPIES", "1"),
    ("VICTORY_CARD_STEPS", "2"),
    // Off: its filler dispatches (500 sends a second) cost the submitting
    // thread more than the card's clocks give back while the CPU sets the
    // frame (9800X3D + RTX 4070, 1440p: 24.0-25.4 fps with it, 27.4-28.2
    // without, 3.7 ms less work a frame on that thread; #542 on an RTX 5090 D
    // agrees). VICTORY_AB in one mode 3 run, 8 s turns, off / on: 30.0 /
    // 27.9 fps, every on turn slower than both off turns beside it (spread
    // between turns 1.75), submit thread worked 32.7 / 36.0 ms.
    ("VICTORY_CARD_AWAKE", "0"),
    // VICTORY_SLOTS_TOGETHER: on since v1.6 (below). Within the spread of
    // VICTORY_AB runs, left off: VICTORY_CARD_IN_SEND, VICTORY_GUARD_WORDS,
    // VICTORY_FRONT_SIFT, VICTORY_FLUSH_SIFT.
    ("VICTORY_CARD_BUFFERS_MIN_KB", "64"),
    ("VICTORY_INDIRECT_WINDOW", "1"),
    ("VICTORY_INDIRECT_BATCH", "2"),
    ("VICTORY_UPLOAD_AHEAD", "1"),
    ("VICTORY_SHOW_AFTER", "1"),
    ("VICTORY_MAP_THREADS", "1"),
    // Shader writes into big write-combined copies stay on the card
    ("VICTORY_WC_NO_BACK", "1"),
    ("VICTORY_WC_NO_BACK_MIN_KB", "1024"),
    // The title's page-mapping copies kept without Windows views
    ("VICTORY_SOFT_VIEWS", "copies"),
    // Textures
    ("VICTORY_TEXTURE_POOL", "1"),
    ("VICTORY_RIPE_BLOCKS", "0"),
    ("VICTORY_TEXTURE_NO_WAIT", "1"),
    // Each texture pass gets 32 ms even when uploads back up.
    ("VICTORY_TEXTURE_CATCHUP", "0"),
    ("VICTORY_TEXTURE_STAGE_MS", "32"),
    ("VICTORY_LEVELS_ON_DEMAND", "0"),
    ("VICTORY_PRELUDE_UPLOADS", "1"),
    ("VICTORY_SHOW_NEW_LATER", "1"),
    ("VICTORY_POOL_SMALL", "1"),
    ("VICTORY_TABLED_REREAD", "1"),
    ("VICTORY_QUEUE_HOST_TEXTURES", "0"),
    // Descriptor heaps' records
    ("VICTORY_HEAP_SYNC_FIRST", "1"),
    ("VICTORY_SYNC_IN_PLACE", "1"),
    ("VICTORY_SPANS_QUICK", "1"),
    ("VICTORY_SYNC_FINE", "1"),
    ("VICTORY_HEAP_SYNC_AT_SUBMIT", "1"),
    // On the recorded walk, 262,144 slots dropped up to 1,900 draws in five seconds.
    // With 393,216 slots every draw fit.
    ("VICTORY_DYNAMIC_SLOTS", "393216"),
    // Light without the title's ray tracing (specular off, matching rt-tester-6)
    ("VICTORY_AMBIENT", "0.8"),
    ("VICTORY_AMBIENT_AIR", "1.5"),
    ("VICTORY_AMBIENT_SPECULAR", "0"),
    // Rays miss every node while the structure builder is off (no garbage
    // light from unbuilt structures: purple/magenta plants). The three picture
    // fixes (`PICTURE_FIXES`) are keys of the shader cache; since v1.9
    // scripts/play-foxhound.ps1 sets them too, and `--no-picture-fixes` (there
    // -NoPictureFixes) leaves them unset.
    ("VICTORY_BVH_MISS", "1"),
    // NaN and infinity in written colours become 0 (no black blobs spread
    // by blur and the temporal upscaler)
    ("VICTORY_NAN_SCRUB", "1"),
    // Near-terrain layers use infinity for a saturated colour channel.
    ("VICTORY_NAN_SCRUB_ONE", "7684dd778f02c82f,768b3b09838ccf17"),
    ("VICTORY_NAN_SCRUB_ONE_AS", "finite"),
    // v1.9: with the misses above, shadow rays answered as occluded (no
    // regular grid of white dots in shade)
    ("VICTORY_BVH_MISS_SHADE", "1"),
    // Pixel programs keep the console's early depth test
    ("VICTORY_EARLY_DEPTH", "1"),
    // 默认跳过人脸重定位和热浪过程；启用人脸修复的启动器会只保留热浪跳过。
    // Left out: the face-relocation compute and the heat-haze pass
    ("VICTORY_LEAVE_OUT", "02384a60fda6f2d0,731a39171b568298"),
    // Pipelines the title makes are written down, for `victory warm`
    ("VICTORY_PIPELINE_BOOK", "1"),
    // With 12 workers off lowest priority and no slow limit, pipelines finished in 38-46 s.
    // They were still being made 170 s into the old run.
    ("VICTORY_PIPELINE_LOWEST", "0"),
    ("VICTORY_PIPELINE_WORKERS", "12"),
    ("VICTORY_PIPELINE_SLOW", "0"),
    // With slot eviction and the host sweep off, the submit thread's sweep fell from 35 to 13-14 ms.
    ("VICTORY_SLOT_EVICT", "0"),
    // Sweeping by the card's need kept it at 8.6-9.0 GB of a 10.5 GB budget on the RTX 4070.
    ("VICTORY_HOST_TEXTURE_SWEEP", "0"),
    // Old command allocators are reused and small buffers share card memory.
    ("VICTORY_ALLOCATOR_TRIM", "1"),
    ("VICTORY_BUDGET_PACK", "1"),
    // The first stable version: alias copies in one copy (upstream 1ef976c3). Windows the CPU fills in card
    // memory it maps (1 GB: about +1.4 fps standing in the cell) are off again: they come on top of the
    // windows' card room, and on a 12 GB card one run in four went past the card's budget while the world
    // loaded, after which DLSS frame generation showed no frame for the rest of the run.
    ("VICTORY_ALIAS_DIRECT", "1"),
    ("VICTORY_WINDOWS_BAR_MB", "0"),
    // The list of pipelines to make at load is saved every 60 s in a file of its own, so a crash or a
    // forced close no longer loses up to ten minutes of it (owner's save, a cutscene's camera cuts: one
    // minute made 16 pipelines on first sight instead of 62, and waited 66 ms for them instead of 861).
    ("VICTORY_EARLY_SAVE_S", "60"),
    // v1.3: the next submission is prepared while the last is sent ('0': off); heavy test scene: frame median 36.1 -> 33.7 and 35.1 -> 35.0 ms, with the striped lock fps 29.1 -> 30.4, > 50 ms 43 -> 29.
    ("VICTORY_SUBMIT_SPLIT", "1"),
    // v1.3: the guards' lock in stripes (heavy test scene: frame median -3.0 / -2.1 / +0.1 ms in three pairs; '0': off).
    ("VICTORY_GUARDS_SHARD", "1"),
    // v1.4: a guarded texture hashed at most once a frame while nothing tells of a write ('0': off). Heavy test
    // scene: texture hashing 3.48 -> 2.01 ms, preparing -0.8 ms; boat cutscene (owner's settings): hashing 6.00 ->
    // 2.65 ms, preparing -1.6 ms, frame median -1.1 ms. Trade: an untold write to a texture that is not hot is found
    // up to 8 frames later, once per texture.
    ("VICTORY_HASH_ONCE", "1"),
    // v1.5: card memory under a second user of the card: small textures apart (with POOL_SMALL above), first
    // uploads only while 512 MB of the budget stay free. With 1280 MB of the card held by another program: "past
    // budget" warnings 512 -> 0, longest frame 1,262 -> 253 ms, the card 1 GB lower.
    // v1.7.3: the host's spare buffers back to the exe's defaults (buffers made ahead, exact copies pooled, send
    // spares: VICTORY_BUFFERS_AHEAD, VICTORY_EXACT_POOL_MB, VICTORY_SEND_SPARE_MB unset): with v1.5's caps a heavy
    // scene's frames were less even (more new memory made and waited for each minute).
    ("VICTORY_POOL_SMALL_APART", "1"),
    ("VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB", "512"),
    // v1.6: the slots of the card's steps written under one hold of the heaps' lock, what they showed before let go
    // together ('0': off). Heavy test scene, VICTORY_AB in one run: the slots 0.254 -> 0.10-0.11 us a fill, about
    // 0.8 ms a frame of preparing; again 0.104 in a second run. (On fps it was inside the spread on 29 Nov.)
    ("VICTORY_SLOTS_TOGETHER", "1"),
    // v1.9: frame generation's rescue (VICTORY_FG_RESCUE) is in the exe, off; '1' turns it on.
    // v1.8.3: one Streamline frame token per title frame, shared by DLSS and frame generation ('0' turns it off).
    // Before, each asked with its own counter; every switch-on that entered the missing-tag mode had the two counters
    // 0 apart modulo 6 (Streamline keeps 6 frames), no clean one did. Test starts with it: 0 missing-tag lines.
    // v1.9.1: VICTORY_SL_ONE_TOKEN no longer set (off): in the owner's by-eye comparison of 2 Dec (window in front,
    // frame generation at 2x both times) play stuttered with it on and not with it off. '1' turns it on.
    // v1.9.3: one Streamline token per frame again, with the simulation-start marker set where two counters set it
    // (VICTORY_SL_TOKEN_AHEAD, lead110): the old missing-tag clash, provoked on Streamline's ring of 32, gives no tag
    // line with it (24 without). It turns the one-token wiring on by itself, so VICTORY_SL_ONE_TOKEN stays unset.
    // '0' or unset: off. VICTORY_SL_DLSS_STEER, VICTORY_SL_SIM_AT_PRESENT and VICTORY_SL_GAP_START stay unset.
    // v1.9.4: VICTORY_SL_TOKEN_AHEAD no longer set: off since v1.9.4 by the owner's eye (2 Dec 07:05), so frame
    // generation is back to v1.9.2's two frame numbers. The code stays as an off switch; '1' turns it on.
    // v1.8: a submission's one asking made first, what lands the direct way noted in the journal after its bytes are
    // in ('0': off). Heavy test scene, separate runs: the asking 2.73-2.85 -> 2.37-2.49 ms a frame (-0.24 to -0.42
    // in every window), nothing asked again after flights. VICTORY_ASK_AHEAD stays off.
    ("VICTORY_ASK_FIRST", "1"),
    // v1.8.1: VICTORY_GPU_RO_SKIP (v1.8's read-only skip) is no longer set, so it is off: with it on the title drew
    // a palm tree where the shore's dead tree stands (one pair, on vs off), and a run with it had 1-4 s frames while
    // the PC paged hard. The code stays, off, for study ('1' turns it on).
    // v1.8.2: the freeze when the world is entered. Upload buffers of our own made resident with their creation, not
    // waited for ('1' or unset: waited for, as before), and a submission's sends in reusable chunks ('0' or unset:
    // off). Boat cutscene, one pair (both on vs both off): the world-entry frame 2,626 -> 1,861 ms, its longest wait
    // for new memory 560 -> 11 ms; play the same within the spread (median 27.5 / 28.1 ms, longest 183 / 138 ms).
    ("VICTORY_WAIT_RESIDENT_UPLOADS", "0"),
    ("VICTORY_SEND_CHUNKS", "1"),
    // v1.8.2 marks trial: write marks. Translated shaders mark the pieces their buffer stores touch, and the compare
    // after a submission looks only at marked pieces ('0' or unset: off, as before; a new shader key). Honour lets the
    // compare skip pieces the marks say are unchanged ('0' or unset: every declared range compared).
    ("VICTORY_WRITE_MARKS", "1"),
    ("VICTORY_MARKS_HONOUR", "1"),
    // v1.8.3: where the card and the title both wrote the same bytes since the last landing, the title's bytes are
    // kept when the card's copy lands (VICTORY_LAND_TITLE_WINS; '0' or unset: the card's, as before).
    // v2.3: OFF. With it on, landing pushed the title's bytes back over the card's (GPU skinning output) while
    // later frames were in flight: black / torn skinned meshes (owner's PC, 5 Dec; tester 7B/4B bisect).
    ("VICTORY_LAND_TITLE_WINS", "0"),
    // v2.3: GPU-written card buffers (skinned vertices) take exact dword-diff uploads, never blind copies or
    // whole pages over the GPU's output, plus the HW RT refit/TLAS ordering fixes: the black / torn character
    // flicker, RT on and off (owner's PC, 5 Dec).
    ("VICTORY_SKIN_ORDER", "1"),
    // v2.3: card buffers by owner (Larp-style): GPU-only buffers skip write-back, refresh and watch; CPU-only
    // buffers go up one way; only shared ones merge (owner's PC, 5 Dec: 82% of card copy traffic skipped).
    ("VICTORY_CARD_OWNER", "1"),
    // v1.8.3: title memory read-only for the card left out of the planner's read test for fills only, still compared
    // and merged; the first difference found there turns it off for the run ('0': off). In-run A/B: planning -36 %,
    // 0 differences in 3 runs, pictures the same.
    ("VICTORY_GPU_RO_PLAN", "1"),
    // v1.9.1: VICTORY_KEEP_SHOWN unset again (kept unchecked, as before v1.9). With 'checked' a moved slot showed the
    // neutral texture about 250 times a second in v1.9's check runs, where earlier versions kept the old texture until
    // the upload landed. 'checked' through --set is still available (after upstream 4e77a5c5 by 101Leafy).
    // v1.9: four DirectStorage workers at normal priority (unset: one per processor off the frame's half, below
    // normal; after upstream PR #4639 by thatblend). Boat, two pairs: the camera spin had fewer frames over 50 ms.
    ("VICTORY_DSTORAGE_WORKERS", "4"),
    ("VICTORY_DSTORAGE_PRIORITY", "0"),
    // v1.9: indirect argument and count ranges kept inside the buffers the call names, and the indirect window
    // never clamping records past that end (from upstream #1321; '0': off, as before). A call past its buffer's end
    // is dropped instead of reading what lies after it.
    ("VICTORY_INDIRECT_RANGE", "1"),
    // v1.9.1: a draw whose pipeline is still being made waits only in the first frame it is asked for, then is dropped
    // until the pipeline is there (VICTORY_PIPELINE_WAIT_ONCE), and that wait is at most 33 ms a frame
    // (VICTORY_PIPELINE_WAIT_MS; the exe's default is 500): no more frames of half a second, every frame, while a
    // pipeline is made on a small library.
    ("VICTORY_PIPELINE_WAIT_ONCE", "1"),
    ("VICTORY_PIPELINE_WAIT_MS", "33"),
    // v1.9.2: the trees' culling programs translated as the title means them (VICTORY_TREE_CULL, after upstream
    // 24556e2b5): palms and mangroves that were missing are drawn. A new shader key: one re-translation at the first
    // start (~1 min). '0' turns it off.
    ("VICTORY_TREE_CULL", "1"),
    // v1.9.7: the water's tile classification and the light probes' variance filter translated (VICTORY_LDS_PROOFS,
    // after upstream 82221d1ac, PR #1773): before, they were refused on this card and their dispatches dropped. An
    // exact proof, no barriers. A new shader key: one re-translation at the first start. '0' turns it off.
    ("VICTORY_LDS_PROOFS", "1"),
    ("VICTORY_FILE_BUFFERED", "1"),
    ("VICTORY_COMPARE_ROOM_KB", "1024"),
    ("VICTORY_WATCH_SKIP_REFUSED", "1"),
    // v1.9.9: start the virtual texture writer pipeline at creation and wait at first use if it is still compiling.
    // This keeps its page draw from being dropped. '0' turns it off.
    ("VICTORY_VT_WRITE_WAIT", "1"),
    // Keep the original remap waits and record the cost of long frames.
    ("VICTORY_REMAP_WAIT_TOUCHING", "count"),
    ("VICTORY_LONG_FRAME_LINES", "1"),
    // v1.9.7: the in-scattering pass (731a39171b568298, left out above through VICTORY_LEAVE_OUT) runs while the camera is
    // under water only (VICTORY_SCATTER_UNDER_WATER): without it the water was almost black there. Above water as before.
    // Nothing when the pass is not left out (the F1 menu's RUN). Anything but '1' turns it off.
    ("VICTORY_SCATTER_UNDER_WATER", "1"),
    // v1.9.4: the game window's focus state is the system's foreground window (VICTORY_FOCUS_REAL, lead110), read at
    // each focus message and checked once a second: the log's focus lines are true from the window's start (a window
    // activated inside its own thread while another program keeps the foreground was said to have "gained" it), and
    // they, the caption and the "frame generation paused" notice name the program in front (its file name and its
    // window's class, never a window's title). Input and the notice's rule as before. '0' turns it off.
    ("VICTORY_FOCUS_REAL", "1"),
    // v1.9.4: the game window brought in front once at its start (VICTORY_FRONT_AT_START, lead110) when the launch's
    // console, a terminal, the desktop, the taskbar or no window is in front: the one in front as the game started, or
    // any of them with no keyboard or mouse input since (after an F1 restart); never from another program. Started
    // behind the console, frame generation showed no frame of its own until a click. '0' turns it off.
    ("VICTORY_FRONT_AT_START", "1"),
    // A preload (F1's PRELOAD SHADERS, --preload) builds only the pipelines earlier runs drew with into the
    // driver's cache, not all ~88k known ones: minutes instead of half an hour after a shader change. '0' for all.
    ("VICTORY_PRELOAD_USED", "1"),
    // v2.1: the changes that passed on 3-4 Dec (scripts\play-foxhound.ps1 gives each one's measured result).
    // Each one off with NAME=0 in victory-settings.txt (an empty value also unsets it).
    // Title threads capped at normal priority, audio's time critical kept (Darner PR #199). Its 0 is the cap:
    // 'off' or an empty value turns it off.
    ("VICTORY_TITLE_PRIORITY_MAX", "0"),
    // The once-a-second sweep on its own thread; slot eviction's VRAM line as room() counts it and its scan off
    // the submit thread (both act only with VICTORY_SLOT_EVICT=1, off above).
    ("VICTORY_SWEEP_OFF_THREAD", "1"),
    ("VICTORY_SLOT_EVICT_KEPT", "1"),
    ("VICTORY_SLOT_EVICT_ASIDE", "1"),
    // Unchanged table entries not looked up again; graphics root arguments the list holds not set again.
    ("VICTORY_TABLE_SAME", "1"),
    ("VICTORY_ROOT_ARG_SKIP", "1"),
    // A title copy flushes only the refreshes it writes over.
    ("VICTORY_SCOPED_WRITES", "1"),
    // Retired descriptor resources collected in batches.
    ("VICTORY_RETIRE_BATCH", "1"),
    // Write-watch asks with a 256 KiB gap.
    ("VICTORY_WATCH_FEW", "1"),
    // The memory five (ram16b step 2): unpooled small windows, a 1 MiB grid, tails, the read-lock look, streams
    // bounded at the next texture.
    ("VICTORY_WINDOWS_UNPOOLED", "1"),
    ("VICTORY_WINDOW_KB", "1024"),
    ("VICTORY_WINDOW_TAILS", "1"),
    ("VICTORY_LOOSE_READ", "1"),
    ("VICTORY_STREAM_BOUND", "1"),
    // DirectStorage reads through worker buffers kept steady (Darner; spare memory capped, STAGING_NEXT off).
    ("VICTORY_DSTORAGE_BUFFERS", "1"),
    ("VICTORY_DSTORAGE_STEADY", "1"),
    // v2.2: the changes that passed on 4 Dec (scripts\play-foxhound.ps1 gives each one's measured result).
    // The texture pass's per-slot work on worker threads; lock-free per-list descriptor references; frames in
    // flight paced so the submit thread no longer waits on the relay lock.
    ("VICTORY_TEXPAR", "1"),
    ("VICTORY_KEEP_REF_LOCAL", "1"),
    ("VICTORY_FLIGHT_PACE", "1"),
    // v2.3: verified RT-OFF/shared picture, flicker, ambient, RAM, streaming, CPU, and latency fixes.
    // (VICTORY_SEND_MOST_MB=128 stays restricted to RAM16_AUTO / RAM16_PROFILE to prevent 16-29 ms
    // relay landing stutters on >=24 GB PCs; VICTORY_UPLOAD_GUARD / VICTORY_PLACED_COPIED /
    // VICTORY_THIN_UPLOAD_ORDER stay opt-in via victory-settings.txt / --set so RT-ON avoids
    // SetPredication / batch-stall / twin-copy overhead; VICTORY_RAYMISS_KEEP=0 restores the
    // verified v2.2-rt-tester base FPS (-21% FPS when enabled); VICTORY_INDIRECT_POOL=1 cuts
    // indirect batch buffer allocs across Mode 3 and RT-ON; VICTORY_HW_RT /
    // VICTORY_PLACED_WAIT / VICTORY_PRESENT_OVERLAP stay unset.)
    ("VICTORY_DLSSG_FIX_CONSTANTS", "1"),
    ("VICTORY_PARTLY_CLAMP", "1"),
    ("VICTORY_NEUTRAL_ALL_KINDS", "1"),
    ("VICTORY_AMBIENT_FILTER", "2"),
    ("VICTORY_STATE_SYNC_FIX", "1"),
    ("VICTORY_SPLIT_HEAP_SYNC", "1"),
    ("VICTORY_DESC_DEFER_CLEAR", "1"),
    ("VICTORY_KEEP_SHOWN_SAFE", "1"),
    ("VICTORY_DESC_PAGE_BOUNDARY", "1"),
    ("VICTORY_TEX_SLOT_SAFE", "1"),
    ("VICTORY_AHEAD_FINISH_SAFE", "1"),
    ("VICTORY_TEXPAR_BATCH_SAFE", "1"),
    ("VICTORY_ALIAS_CACHE_SAFE", "1"),
    ("VICTORY_RES_RETRY_TRANSIENT", "1"),
    ("VICTORY_AMBIENT_FAST", "1"),
    ("VICTORY_AMBIENT_HOLD", "0.6"),
    ("VICTORY_AMBIENT_GUARD", "1"),
    ("VICTORY_AMBIENT_AIR_ROOM", "1"),
    ("VICTORY_VEHICLE_STREAM_SAFE", "1"),
    ("VICTORY_RESIDENT_FAST", "1"),
    ("VICTORY_CACHE_DIET", "1"),
    ("VICTORY_NO_MIRROR", "1"),
    ("VICTORY_TEX_COPIES_RELEASE", "1"),
    ("VICTORY_TEXTURE_SUPERSEDED", "1"),
    ("VICTORY_LIST_FAST_V2", "1"),
    ("VICTORY_REFRESH_FAST", "1"),
    ("VICTORY_SUBMIT_STEPS_FAST", "1"),
    ("VICTORY_WIDE_FAST", "1"),
    ("VICTORY_RELAY_HITCH_FIX", "1"),
    ("VICTORY_INPUT_FAST", "1"),
    ("VICTORY_SUBMIT_HOTPATH_V2", "1"),
    ("VICTORY_LIST_WORKERS_SMART", "1"),
    ("VICTORY_HLE_FAST", "1"),
    ("VICTORY_TEX_SIMD_FAST", "1"),
    ("VICTORY_WC_STREAM_FAST", "1"),
    ("VICTORY_SENDER_FAST", "1"),
    ("VICTORY_COMPARE_FETCH_FAST", "1"),
    ("VICTORY_REMAP_FAST", "1"),
    ("VICTORY_WATCH_ASK_FAST", "1"),
    ("VICTORY_PM4_FAST", "1"),
    ("VICTORY_PSO_LOOKUP_FAST", "1"),
    ("VICTORY_INDIRECT_HEAP_FAST", "1"),
    ("VICTORY_DESC_SLOT_FAST", "1"),
    ("VICTORY_REFLEX_BOOST", "1"),
    ("VICTORY_ALIAS_CAST", "1"),
    ("VICTORY_CLAMP_AHEAD", "1"),
    ("VICTORY_INDOOR_BLOOM_FIX", "1"),
    ("VICTORY_HYBRID_PCORE", "1"),
    ("VICTORY_X3D_CCD_PIN", "1"),
    ("VICTORY_SLOT_EVICT_ON_FULL", "1"),
    ("VICTORY_INDIRECT_POOL", "1"),
    ("VICTORY_RAYMISS_KEEP", "0"),
    // v2.3: verified RT-ON-only switches (zero effect when VICTORY_HW_RT is unset/0).
    ("VICTORY_RT_SHADOW_FIX", "1"),
    ("VICTORY_HWRT_MIN_T", "1"),
    ("VICTORY_HW_RT_FAST_LOAD", "1"),
    ("VICTORY_HW_RT_SKIN_SYNC", "1"),
    ("VICTORY_HW_RT_EVICT_SAFE", "1"),
    ("VICTORY_HW_RT_PERF", "1"),
    ("VICTORY_REFLECT_SHADERS", "rt"),
    ("VICTORY_EXACT64", "rt"),
];

/// A card with less of its own (dedicated) memory than this, in MB, gets the
/// 8 GB profile (`CARD8`). `$card8BelowMB` in scripts\launch-checks.ps1.
const CARD8_BELOW_MB: u64 = 10_000;
/// The 8 GB profile: switches that go over `SETTINGS` on a card with less than
/// `CARD8_BELOW_MB` of its own memory, or with `--card-8gb`. What the menu
/// saved and `--set` still go over these. The same table is `$card8` in
/// scripts\play-foxhound.ps1 (a test below reads it).
const CARD8: &[(&str, &str)] = &[
    // v1.9.5, the low spec mode: textures get at most 80 % of the card's budget (never raised
    // above a tighter setting such as 4x MFG's 74 %), memory windows stay in system memory,
    // and v2.3's VRAM-tight suite cuts ~450-750 MiB of non-texture/empty-heap VRAM waste
    // with zero texture-quality loss.
    ("VICTORY_TEXTURE_ROOM_PERCENT", "80"),
    ("VICTORY_WINDOWS_BAR_MB", "0"),
    ("VICTORY_VRAM_TIGHT", "1"),
];

/// Applies `card8` without raising an already-tighter `VICTORY_TEXTURE_ROOM_PERCENT`
/// upward (e.g., 3x-6x MFG's 74% stays 74%, never overwritten upward to 80%).
fn apply_card8_settings(s: &mut BTreeMap<String, String>, card8: &[(&str, &str)]) {
    for &(k, v) in card8 {
        if k == "VICTORY_TEXTURE_ROOM_PERCENT"
            && let (Some(cur), Ok(next)) = (
                s.get(k).and_then(|cur| cur.parse::<u32>().ok()),
                v.parse::<u32>(),
            )
            && cur < next
        {
            continue;
        }
        s.insert(k.to_owned(), v.to_owned());
    }
}

/// Whether this start takes the 8 GB profile: `--no-card-8gb` never (and over
/// `--card-8gb`), `--card-8gb` always, else on a card with less than
/// `CARD8_BELOW_MB` of its own memory; memory not read (`None`): not.
fn card8_on(o: &Play, card_mb: Option<u64>) -> bool {
    !o.no_card_8gb && (o.card_8gb || card_mb.is_some_and(|mb| mb < CARD8_BELOW_MB))
}

/// Atomically resolves `(name, dedicated_mb)` of the single card the game takes
/// (`victory_hle::adapter::selected_card`), so name and VRAM never come from
/// different adapters on hybrid iGPU + dGPU laptops.
fn selected_card() -> Option<(String, Option<u64>)> {
    victory_hle::adapter::selected_card().map(|(name, mb)| (name, (mb > 0).then_some(mb)))
}

/// The window's line about the 8 GB profile, as the PowerShell launcher's
/// (scripts\launch-checks.ps1, `Format-LaunchChecks`): a card under the limit
/// says its memory; the profile asked on another card (or memory not read)
/// says only that it is on; else none. `empty`: the table has no switches yet.
fn card8_line(o: &Play, card_mb: Option<u64>, empty: bool) -> Option<String> {
    let on = card8_on(o, card_mb);
    let mut how = if o.no_card_8gb {
        "(--no-card-8gb)"
    } else if o.card_8gb {
        "(asked with --card-8gb)"
    } else {
        "(--no-card-8gb turns it off)"
    }
    .to_owned();
    if on && empty {
        how.push_str("; no switches in it yet");
    }
    match card_mb.filter(|mb| *mb < CARD8_BELOW_MB) {
        Some(mb) => Some(format!(
            "The card has {mb} MB of its own memory, under 10 GB: the game's budget on it is about {} MB, less what other programs hold. Expect textures to sharpen later and short stutters in busy scenes; close other programs that use the card, and DLSS Performance or the Series S profile (F1 menu) leave more room. The 8 GB profile is {} {how}.",
            mb * 7 / 8,
            if on { "on" } else { "off" }
        )),
        None if on => Some(format!("The 8 GB profile is on {how}.")),
        None => None,
    }
}

/// A PC with less physical RAM than this, in MB (20 GiB), automatically gets
/// the 16 GB RAM savings (`RAM16_AUTO`). `$ram16BelowMB` in scripts\launch-checks.ps1.
const RAM16_BELOW_MB: u64 = 20_480;

/// Extra Private RAM savings layered automatically on top of `SETTINGS` on PCs
/// with less than `RAM16_BELOW_MB` of physical RAM (16 GB PCs), or with
/// `--ram-16gb`. Includes `VICTORY_SEND_MOST_MB=128` (128 MiB upload slicing),
/// kept off on >=20 GiB PCs so BOAT turns stay free of relay landing stutters.
/// `--no-ram-16gb` turns them off; what the menu saved (`victory-settings.txt`,
/// including `NAME=0`) and `--set` still win over these. The same table is
/// `$ram16Auto` in scripts\play-foxhound.ps1 (a test below reads it).
const RAM16_AUTO: &[(&str, &str)] = &[
    ("VICTORY_NO_MIRROR", "1"),
    ("VICTORY_TEX_COPIES_RELEASE", "1"),
    ("VICTORY_TEXTURE_SUPERSEDED", "1"),
    ("VICTORY_SEND_MOST_MB", "128"),
];

/// Whether this start takes the automatic 16 GB RAM savings: `--no-ram-16gb`
/// never (and over `--ram-16gb`), `--ram-16gb` always, else on a PC with less
/// than `RAM16_BELOW_MB` (20 GiB) of physical RAM; RAM not read (`None`): not.
fn ram16_auto_on(o: &Play, ram_mb: Option<u64>) -> bool {
    !o.no_ram_16gb && (o.ram_16gb || ram_mb.is_some_and(|mb| mb < RAM16_BELOW_MB))
}

/// Common RAM/VRAM-saving switches of the Mode 16 16 GB RAM profile (`--ram16`
/// or `VICTORY_RAM16_PROFILE=1` in `victory-settings.txt` / env). GPU-VRAM-aware
/// and FG-aware texture room / keep-free / BAR window tuning is applied by
/// [`apply_ram16_settings`]. `VICTORY_DSTORAGE_STAGING_MB` is intentionally
/// left unset so `VICTORY_DSTORAGE_BUFFERS=1` keeps its 250 ms adaptive
/// pressure staging (`256 -> 64 -> 32 MiB`). The same base table is
/// `$ram16Settings` in scripts\play-foxhound.ps1 (a test below reads it).
const RAM16_PROFILE: &[(&str, &str)] = &[
    ("VICTORY_PIPELINE_WORKERS", "6"),
    ("VICTORY_ALLOCATOR_TRIM", "1"),
    ("VICTORY_ALLOCATOR_TRIM_S", "15"),
    // 128 MiB upload slicing + idle L0 Shared GPU memory pool caps on 16 GB RAM: send spares
    // (768 -> 128 MB, matching 4x 32 MB chunks), exact buffer pool (256 -> 64 MB), upload/shared
    // copy-source spare pool (1024x2 -> 128 MB), and VRAM-tight non-texture cuts.
    ("VICTORY_SEND_MOST_MB", "128"),
    ("VICTORY_SEND_SPARE_MB", "128"),
    ("VICTORY_EXACT_POOL_MB", "64"),
    ("VICTORY_UPLOAD_POOL_MB", "128"),
    ("VICTORY_VRAM_TIGHT", "1"),
];

/// Whether this start takes the Mode 16 16 GB RAM profile: `--ram16`, or
/// `VICTORY_RAM16_PROFILE=1` in `victory-settings.txt` (winning over the
/// inherited environment) or the process environment.
fn ram16_profile_on(o: &Play, menu: &[(String, String)], env_val: Option<&str>) -> bool {
    let req = menu
        .iter()
        .rev()
        .find(|(k, _)| k == "VICTORY_RAM16_PROFILE")
        .map(|(_, v)| v.as_str())
        .or(env_val);
    o.ram16 || req == Some("1")
}

/// Applies the Mode 16 16 GB RAM profile with GPU-VRAM-aware and
/// Frame-Generation-aware VRAM/BAR balance, matching `Set-Ram16Settings` in
/// `scripts\play-foxhound.ps1`.
fn apply_ram16_settings(
    s: &mut BTreeMap<String, String>,
    card_mb: Option<u64>,
    card8_on: bool,
    fg_on: bool,
) {
    for &(k, v) in RAM16_PROFILE {
        s.insert(k.to_owned(), v.to_owned());
    }
    let mb = card_mb.unwrap_or(0);
    if fg_on {
        s.insert("VICTORY_WINDOWS_BAR_MB".to_owned(), "0".to_owned());
        s.remove("VICTORY_WINDOWS_BAR_CEIL_PERCENT");
        if card8_on {
            s.insert("VICTORY_TEXTURE_KEEP_FREE_MB".to_owned(), "512".to_owned());
        } else if mb >= CARD8_BELOW_MB {
            s.remove("VICTORY_TEXTURE_KEEP_FREE_MB");
        } else {
            s.insert("VICTORY_TEXTURE_KEEP_FREE_MB".to_owned(), "256".to_owned());
        }
        return;
    }
    if card8_on {
        if mb > 0 && mb < 7_000 {
            s.insert("VICTORY_TEXTURE_ROOM_PERCENT".to_owned(), "90".to_owned());
            s.insert("VICTORY_TEXTURE_KEEP_FREE_MB".to_owned(), "256".to_owned());
            s.insert("VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB".to_owned(), "256".to_owned());
            s.insert("VICTORY_WINDOWS_BAR_MB".to_owned(), "512".to_owned());
            s.insert("VICTORY_WINDOWS_BAR_CEIL_PERCENT".to_owned(), "85".to_owned());
        } else {
            s.insert("VICTORY_TEXTURE_ROOM_PERCENT".to_owned(), "92".to_owned());
            s.insert("VICTORY_TEXTURE_KEEP_FREE_MB".to_owned(), "256".to_owned());
            s.insert("VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB".to_owned(), "256".to_owned());
            s.insert("VICTORY_WINDOWS_BAR_MB".to_owned(), "1280".to_owned());
            s.insert("VICTORY_WINDOWS_BAR_CEIL_PERCENT".to_owned(), "88".to_owned());
        }
    } else if mb >= 14_000 {
        s.remove("VICTORY_TEXTURE_ROOM_PERCENT");
        s.remove("VICTORY_TEXTURE_KEEP_FREE_MB");
        s.insert("VICTORY_WINDOWS_BAR_MB".to_owned(), "2048".to_owned());
        s.insert("VICTORY_WINDOWS_BAR_CEIL_PERCENT".to_owned(), "88".to_owned());
    } else if mb >= CARD8_BELOW_MB {
        s.remove("VICTORY_TEXTURE_ROOM_PERCENT");
        s.remove("VICTORY_TEXTURE_KEEP_FREE_MB");
        s.insert("VICTORY_WINDOWS_BAR_MB".to_owned(), "1536".to_owned());
        s.insert("VICTORY_WINDOWS_BAR_CEIL_PERCENT".to_owned(), "88".to_owned());
    } else {
        s.insert("VICTORY_TEXTURE_ROOM_PERCENT".to_owned(), "90".to_owned());
        s.insert("VICTORY_TEXTURE_KEEP_FREE_MB".to_owned(), "256".to_owned());
        s.insert("VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB".to_owned(), "256".to_owned());
        s.insert("VICTORY_WINDOWS_BAR_MB".to_owned(), "512".to_owned());
        s.insert("VICTORY_WINDOWS_BAR_CEIL_PERCENT".to_owned(), "85".to_owned());
    }
}

/// Total physical RAM on this PC, in MiB (`GlobalMemoryStatusEx`), or `None` if unavailable.
fn total_ram_mb() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    const _: () = assert!(size_of::<MemoryStatusEx>() == 64);
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a valid `MEMORYSTATUSEX` with `dwLength` initialized.
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.total_phys > 0 {
        Some(status.total_phys >> 20)
    } else {
        None
    }
}

/// Console notice for the automatic 16 GB RAM savings when on or on a <20 GiB PC.
fn ram16_auto_line(o: &Play, ram_mb: Option<u64>) -> Option<String> {
    let on = ram16_auto_on(o, ram_mb);
    let how = if o.no_ram_16gb {
        "(--no-ram-16gb)"
    } else if o.ram_16gb {
        "(asked with --ram-16gb)"
    } else {
        "(--no-ram-16gb turns it off)"
    };
    match ram_mb.filter(|mb| *mb < RAM16_BELOW_MB) {
        Some(mb) => Some(format!(
            "This PC has {mb} MB of physical RAM (under 20 GB): automatic 16 GB RAM savings are {} {how}.",
            if on { "on" } else { "off" }
        )),
        None if on => Some(format!("Automatic 16 GB RAM savings are on {how}.")),
        None => None,
    }
}

/// The card this start names for the game (`VICTORY_ADAPTER`): from `--set`
/// (the last; empty: none named), else what the menu saved (empty there: the
/// window's own stays, as `settings` leaves it). None: the window's own, which
/// `prepare` keeps (`KEPT`).
fn named_adapter(o: &Play, menu: &[(String, String)]) -> Option<String> {
    let set = o
        .more
        .iter()
        .rev()
        .filter_map(|m| m.split_once('='))
        .find(|(k, _)| k.trim() == "VICTORY_ADAPTER")
        .map(|(_, v)| v.trim().to_owned());
    set.or_else(|| {
        menu.iter().rev().find(|(k, _)| k == "VICTORY_ADAPTER").map(|(_, v)| v.clone()).filter(|v| !v.is_empty())
    })
}

/// Path settings a start keeps from its surroundings; every other
/// `VICTORY_...` variable is cleared before the settings are put in (a
/// restart from the menu inherits the last run's).
///
/// `VICTORY_HOME` and `VICTORY_ADAPTER` are read again after the clearing:
/// the cache and save folders (`Config::load` in `run`), the restart the F1
/// menu or the warm-up starts (which inherits this environment), and the
/// card the host device is made on. Cleared, the caches and saves went to
/// `%LOCALAPPDATA%` with `VICTORY_HOME` set (#472), and a named card was
/// passed over for the one with the most memory.
pub(crate) const KEPT: &[&str] = &[
    "VICTORY_HOME",
    "VICTORY_ADAPTER",
    "VICTORY_CONFIG",
    "VICTORY_GAME_DIR",
    "VICTORY_CACHE_DIR",
    "VICTORY_DATA_DIR",
    "VICTORY_STREAMLINE_DIR",
    "VICTORY_FIDELITYFX_DIR",
    "VICTORY_VFG_RUNTIME",
    "VICTORY_LOG",
    "VICTORY_RAM16_PROFILE",
    // Set (to the old process's GetTickCount) only by the F1 menu's restart (crates\victory-gpu\src\host\menu.rs), carried to
    // the game; PLAY_FRAMEGEN.cmd clears it for an ordinary start.
    "VICTORY_MENU_RESTART",
];

const FG_TYPES: [&str; 5] = ["auto", "dlss", "fsr", "fsr4", "vfg"];
/// The default mouse and keyboard bindings, written beside the settings on first use.
const MNK_BINDINGS: &str = include_str!("../../../bindings.ini");

const RESOLUTIONS: [&str; 3] = ["1440", "1080to1440", "4k"];
const DLSS_MODES: [&str; 6] = ["off", "dlaa", "quality", "balanced", "performance", "ultraperformance"];
/// The Series S scene heights the F1 menu offers and the DLSS mode of each: the picture
/// is 1920x1080, the scene that mode's share of it (720: the game's own size, and what
/// it stays at without DLSS: the title's own FidelityFX path from 540 stopped it at the
/// start, 0xc0000094, a division by zero in the title, 2026-11-28).
/// 360 (ultra performance) is also the one size DLSS takes where a driver-side DLSS override
/// at ultra performance answers 640x360 for every mode (an RTX 3060, 2026-11-28).
/// No 1080: with its scene at DLAA's 1920x1080 the Series S title stops during the boot
/// screens (`Mode::on_console`, #707, #710), so DLAA asked on Series S (the DLSS line,
/// `--dlss dlaa`, a 1080 saved before) is 720's quality.
const S_SIZES: [(&str, &str); 4] = [("720", "quality"), ("626", "balanced"), ("540", "performance"), ("360", "ultraperformance")];

#[derive(clap::Args, Clone, Debug)]
pub(crate) struct Play {
    /// The title's executable. Without it: `game_scarlett_master.exe` beside
    /// this program, else in the current folder.
    exe: Option<PathBuf>,
    /// The Series S profile (1280x720 inside: faster, softer).
    #[arg(long)]
    series_s: bool,
    /// 1440: output and scene 2560x1440; 1080to1440: scene 1920x1080
    /// upscaled by the title; 4k: the stock 3840x2160 output.
    #[arg(long, default_value = "1440", value_parser = RESOLUTIONS)]
    res: String,
    /// DLSS in place of the title's upscaling (needs NVIDIA's files); dlaa is
    /// quality on Series S, whose game stops at DLAA's scene size.
    #[arg(long, default_value = "quality", value_parser = DLSS_MODES)]
    dlss: String,
    /// DLSS frame generation on from the start: frames shown for each one
    /// rendered, 2 to 6. Without it, it is off (see `--framegen-ready`).
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..=6))]
    framegen: Option<u32>,
    /// Frame generation made ready but off at the start, so that the F1 menu
    /// switches it while playing. Not by default: ready but off, frames go
    /// through Streamline's swap chain, which held an RTX 5070 Ti's first
    /// playable part at 14 a second (20 without).
    #[arg(long)]
    framegen_ready: bool,
    /// (The default now; still taken.)
    #[arg(long)]
    no_framegen_ready: bool,
    /// Which frame generation: auto (DLSS frame generation on RTX 40+, FSR 4 /
    /// FSR 3 with PC FidelityFX upscaler on AMD RDNA 2/3/3.5/4, else AMD FSR 3),
    /// dlss, fsr (2X at most), fsr4 (AMD PC FidelityFX FSR 3.1/4 upscaler +
    /// FSR 4 / FSR 3 FG, 2X at most), or vfg (optional NVIDIA Video Effects,
    /// 2X-6X on RTX + CUDA 12).
    #[arg(long, default_value = "auto", value_parser = FG_TYPES)]
    fg_type: String,
    /// Frames a second at most (30: the title's own rate; 1000: no cap).
    #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u32).range(1..=1000))]
    fps: u32,
    /// Add or override a switch, as often as needed: `--set VICTORY_X=1`.
    #[arg(long = "set", value_name = "NAME=VALUE")]
    more: Vec<String>,
    /// Make every shader before the title starts (`victory preload`, as the
    /// F1 menu's "PRELOAD SHADERS" does): a while, maybe long.
    #[arg(long)]
    pub(crate) preload: bool,
    /// The 8 GB profile on whatever the card's memory (it is on by itself on
    /// a card with less than 10,000 MB of its own).
    #[arg(long = "card-8gb")]
    card_8gb: bool,
    /// The 8 GB profile off whatever the card's memory (over `--card-8gb`).
    #[arg(long = "no-card-8gb")]
    no_card_8gb: bool,
    /// Extra 16 GB RAM savings on whatever the PC's physical RAM (on by
    /// themselves on PCs with less than 20,480 MB of physical RAM).
    #[arg(long = "ram-16gb")]
    ram_16gb: bool,
    /// Extra 16 GB RAM savings off whatever the PC's physical RAM (over `--ram-16gb`).
    #[arg(long = "no-ram-16gb")]
    no_ram_16gb: bool,
    /// The Mode 16 16 GB RAM profile (Series S, frame generation off, adaptive VRAM/BAR
    /// balance and lower RAM caps; also enabled by `VICTORY_RAM16_PROFILE=1`).
    #[arg(long)]
    ram16: bool,
    /// The picture fixes (VICTORY_BVH_MISS, VICTORY_NAN_SCRUB,
    /// VICTORY_BVH_MISS_SHADE) left unset, as before v1.9; the menu and
    /// `--set` still go over this.
    #[arg(long)]
    no_picture_fixes: bool,
    /// Darker water, faster on GPU-limited PCs (VICTORY_WATER_LIGHT=0;
    /// without it unset, as before).
    #[arg(long)]
    low_water_light: bool,
}

/// The picture fixes in `SETTINGS`, left out with `--no-picture-fixes`.
pub(crate) const PICTURE_FIXES: [&str; 5] = [
    "VICTORY_BVH_MISS",
    "VICTORY_NAN_SCRUB",
    "VICTORY_NAN_SCRUB_ONE",
    "VICTORY_NAN_SCRUB_ONE_AS",
    "VICTORY_BVH_MISS_SHADE",
];

/// What a preload is, said before it begins.
pub(crate) fn explain_preload(used: bool) {
    println!();
    println!("Preloading shaders: every shader of the title is translated, then the pipelines the game");
    println!("made in earlier runs are built, and those it needs while loading are stored where it loads");
    println!("them from at the start, so it does not stop to make them while you play.");
    if used {
        println!("Only the pipelines your earlier runs drew with are built (VICTORY_PRELOAD_USED=1 / --used).");
    }
    println!("This takes a while, and possibly a long time, depending on your hardware (CPU above all).");
    println!("What is done is kept: stopped (close this window), the next preload goes on from there.");
    println!("A later update of this build, or a new graphics driver, may need a new preload.");
    println!();
}

/// Runs `victory preload` over the title's folder with this start's settings
/// (the translations depend on them), then lets the start go on, whatever came of it.
/// `used`: only the pipelines earlier runs drew with (`--used`: a
/// `VICTORY_PRELOAD_USED=1` from the environment `prepare` cleared still counts).
/// `auto`: `--auto`, which ends at once when the library is prepared already.
pub(crate) fn preload(exe: &Path, used: bool, auto: bool) {
    let folder = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    let began = std::time::Instant::now();
    let done = std::env::current_exe().and_then(|program| {
        std::process::Command::new(program)
            .arg("preload")
            .arg(&folder)
            .args(used.then_some("--used"))
            .args(auto.then_some("--auto"))
            // Its own lines in this window; the start's log is the title's.
            .env_remove("VICTORY_LOG_FILE")
            .status()
    });
    let minutes = began.elapsed().as_secs_f64() / 60.0;
    match done {
        Ok(s) if s.success() => println!("Shaders preloaded in {minutes:.1} min. Starting the game."),
        Ok(s) => println!("The preload stopped ({s}) after {minutes:.1} min; what it did is kept. Starting the game."),
        Err(e) => println!("The preload did not start ({e}). Starting the game."),
    }
}

/// `VICTORY_PRELOAD_AUTO=1`: a used-only preload once the shaders changed.
/// This process has no card open, so it never computes the library's stamp
/// itself: it only reads what the last finished preload prepared the library
/// for (`preload-prepared.txt`) and what the last run's library open saw
/// (`preload-opened.txt`), both beside the library, and starts `preload
/// --used --auto` when they or this program differ; that one compares with
/// the card open and ends at once when nothing changed.
pub(crate) fn auto_preload(exe: &Path) {
    use victory_hle::known_pipelines as known;
    let Ok(dir) = crate::warm::folder() else { return };
    let prepared = known::Stamp::read(&dir.join(known::PREPARED_FILE));
    let opened = known::Stamp::read(&dir.join(known::OPENED_FILE));
    let last = match prepared.as_ref().map(|p| p.seconds) {
        Some(s) if s > 0 => format!("the last preload took {:.1} min", s as f64 / 60.0),
        _ => "no preload timed yet".to_owned(),
    };
    match known::auto_preload(prepared.as_ref(), opened.as_ref(), &known::exe_id()) {
        known::AutoPreload::Skip => println!("Shaders: prepared for this build already (VICTORY_PRELOAD_AUTO=1; {last})."),
        known::AutoPreload::Run(why) => {
            println!("Shaders: {why}: checking, and preloading the pipelines your runs used if needed (VICTORY_PRELOAD_AUTO=1; {last}).");
            preload(exe, true, true);
        }
    }
}

/// `path` without the verbatim prefix `fs::canonicalize` gives it on Windows:
/// `\\?\C:\x` becomes `C:\x`, and a network share's `\\?\UNC\server\share\x`
/// (or a mapped drive's) becomes `\\server\share\x`.
fn without_verbatim_prefix(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    match text.strip_prefix(r"\\?\UNC\") {
        Some(rest) => PathBuf::from(format!(r"\\{rest}")),
        None => PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(text)),
    }
}

/// `%LOCALAPPDATA%\victory`, or the folder `VICTORY_HOME` names.
pub(crate) fn home() -> Result<PathBuf> {
    if let Some(home) = victory_core::config::home_override() {
        return Ok(home);
    }
    let base = std::env::var_os("LOCALAPPDATA").context("no %LOCALAPPDATA% to keep settings and logs in")?;
    Ok(PathBuf::from(base).join("victory"))
}

/// Where `victory get-dlss` puts NVIDIA's files.
fn nvidia_home() -> Result<PathBuf> {
    Ok(home()?.join("nvidia-sdk"))
}

fn has_streamline(dir: &Path) -> bool {
    dir.join("sl.interposer.dll").is_file()
}

/// Where `victory get-vfg` puts NVIDIA's official `nvidia-vfx` runtime DLLs.
fn vfg_home() -> Result<PathBuf> {
    Ok(nvidia_home()?.join("vfg"))
}

fn has_vfg(dir: &Path) -> bool {
    VFG_FILES.iter().all(|f| dir.join(f).is_file())
}

/// The folder with NVIDIA's official VFG runtime DLLs: `VICTORY_VFG_RUNTIME`,
/// where `victory get-vfg` puts them, or `nvidia-sdk\vfg` beside this program
/// or at the repository root.
fn vfg_dir(here: &Path) -> Option<PathBuf> {
    let named = std::env::var_os("VICTORY_VFG_RUNTIME").filter(|v| !v.is_empty()).map(PathBuf::from);
    let ours = vfg_home().ok();
    let repo_vfg = here.parent().and_then(Path::parent).map(|r| r.join("nvidia-sdk").join("vfg"));
    let beside = [here.join("nvidia-sdk").join("vfg")];
    named.into_iter().chain(ours).chain(beside).chain(repo_vfg).find(|d| has_vfg(d))
}

/// Explicit `VICTORY_STREAMLINE_DIR` from `--set`, `victory-settings.txt`, or
/// the process environment.
fn named_streamline_dir(o: &Play, menu: &[(String, String)]) -> Option<PathBuf> {
    o.more
        .iter()
        .rev()
        .filter_map(|m| m.split_once('='))
        .find(|(k, _)| k.trim() == "VICTORY_STREAMLINE_DIR")
        .map(|(_, v)| v.trim().to_owned())
        .or_else(|| {
            menu.iter()
                .rev()
                .find(|(k, _)| k == "VICTORY_STREAMLINE_DIR")
                .map(|(_, v)| v.trim().to_owned())
        })
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("VICTORY_STREAMLINE_DIR").filter(|v| !v.is_empty()).map(PathBuf::from))
}

/// The folder with NVIDIA's files: explicit `named` (`--set` / `victory-settings.txt` /
/// `VICTORY_STREAMLINE_DIR`), then local beside this program (`here\nvidia-sdk\...`,
/// `<repo>\nvidia-sdk\...`, or `here`), then where `get-dlss` puts them under
/// `%LOCALAPPDATA%\victory` (so user-placed or modified local SDK DLLs win over older
/// global copies).
fn streamline_dir_from(named: Option<PathBuf>, here: &Path, nvidia_home_dir: Option<PathBuf>) -> Option<PathBuf> {
    let repo_sl = here
        .parent()
        .and_then(Path::parent)
        .map(|r| r.join("nvidia-sdk").join("Streamline").join("bin").join("x64"));
    let local_sl = here.join("nvidia-sdk").join("Streamline").join("bin").join("x64");
    let ours = nvidia_home_dir.map(|d| d.join("Streamline").join("bin").join("x64"));
    named
        .into_iter()
        .chain(std::iter::once(local_sl))
        .chain(repo_sl)
        .chain(std::iter::once(here.to_path_buf()))
        .chain(ours)
        .find(|d| has_streamline(d))
}

fn streamline_dir(o: &Play, menu: &[(String, String)], here: &Path) -> Option<PathBuf> {
    streamline_dir_from(named_streamline_dir(o, menu), here, nvidia_home().ok())
}

/// Where `victory get-fsr` puts AMD's files.
fn amd_home() -> Result<PathBuf> {
    Ok(home()?.join("amd-fidelityfx"))
}

fn has_fsr(dir: &Path) -> bool {
    FSR_FILES.iter().all(|f| dir.join(f).is_file())
}

fn has_pc_fsr(dir: &Path) -> bool {
    dir.join(FSR_UPSCALER_FILE).is_file()
}

/// The folder with AMD's FidelityFX DLLs: the one `VICTORY_FIDELITYFX_DIR` names,
/// where `get-fsr` puts them, or beside this program (a `fidelityfx` folder,
/// a repository's `amd-sdk`, or the files themselves).
fn fidelityfx_dir(here: &Path, need_upscaler: bool) -> Option<PathBuf> {
    let named = std::env::var_os("VICTORY_FIDELITYFX_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let ours = amd_home().ok();
    let repo_fx = here.parent().and_then(Path::parent).map(|r| r.join("amd-sdk").join("FidelityFX").join("bin"));
    let beside = [here.join("fidelityfx"), here.join("amd-sdk").join("FidelityFX").join("bin"), here.to_path_buf()];
    named.into_iter().chain(ours).chain(beside).chain(repo_fx).find(|d| {
        if need_upscaler { has_fsr(d) && has_pc_fsr(d) } else { has_fsr(d) }
    })
}

/// `list` (a `VICTORY_LEAVE_OUT` value, hashes split by commas) with `hash` added once
/// (Darner `8796899`, GPL-3.0-or-later).
fn with_left_out(list: &str, hash: &str) -> String {
    if list.split(',').any(|h| h.trim().eq_ignore_ascii_case(hash)) {
        list.to_owned()
    } else if list.trim().is_empty() {
        hash.to_owned()
    } else {
        format!("{},{hash}", list.trim_end_matches(','))
    }
}

/// An AMD Radeon card, by its adapter name ("AMD Radeon RX 9070 XT", "Radeon RX 6600 XT").
fn amd_card(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("radeon") || n.starts_with("amd ")
}

/// Whether `name` names a GPU without NVIDIA DLSS (AMD, Intel, GeForce GTX / GT),
/// matching `Test-CardWithoutDlss` in `scripts\launch-checks.ps1`.
fn card_without_dlss(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    amd_card(name)
        || lower.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == "amd")
        || lower.contains("intel")
        || lower.contains("geforce gtx")
        || lower.contains("geforce gt ")
}

/// Whether a frame generation type (F1's, or `--fg-type`) maps to `fsr4` on an AMD
/// card that supports PC FidelityFX FSR 3.1 / FSR 4: `auto` and `fsr` (which needs
/// DLSS and so never runs on AMD; Darner `a48bcd4`, GPL-3.0-or-later).
fn amd_takes_fsr4(fg_type: &str) -> bool {
    matches!(fg_type, "auto" | "fsr")
}

/// An AMD RDNA 2 / 3 / 3.5 (e.g. Radeon 8060S, 890M) / 4 card that can use
/// AMD's PC FidelityFX FSR 4 upscaler (with FSR 3.1 fallback where FSR 4 is absent;
/// Darner PR #53 `5345be7`/`295621e`, `ggwp`, GPL-3.0-or-later).
fn amd_fsr4_card(name: &str) -> bool {
    if !amd_card(name) {
        return false;
    }
    let clean: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { ' ' }).collect();
    let words: Vec<&str> = clean.split_whitespace().collect();
    for pair in words.windows(2) {
        if pair[0] == "RX"
            && pair[1].len() == 4
            && pair[1].bytes().all(|b| b.is_ascii_digit())
            && matches!(pair[1].as_bytes()[0], b'6' | b'7' | b'9')
        {
            return true;
        }
    }
    words.iter().any(|w| {
        let b = w.as_bytes();
        (b.len() == 5 && b[0] == b'8' && b[1] == b'0' && b[2].is_ascii_digit() && b[3].is_ascii_digit() && b[4] == b'S')
            || (b.len() == 4 && b[0] == b'8' && b[1].is_ascii_digit() && b[2].is_ascii_digit() && b[3] == b'M')
    })
}

/// On AMD RDNA 2/3/3.5/4 cards, upgrades `auto` and `fsr` (whether from CLI or
/// saved in `victory-settings.txt`) to `fsr4` so the PC FidelityFX upscaler and
/// FSR 4 / FSR 3 frame generation run cleanly without DLSS (Darner `a48bcd4`,
/// GPL-3.0-or-later). Guaranteed no-op on NVIDIA cards.
fn apply_amd_fsr4_choice(
    effective: &mut Play,
    menu: &mut [(String, String)],
    adapter_name: Option<&str>,
) -> Option<&'static str> {
    let fg_chosen = menu
        .iter()
        .rev()
        .find(|(k, v)| k == "VICTORY_MENU_FG_TYPE" && FG_TYPES.contains(&v.as_str()))
        .map_or_else(|| effective.fg_type.clone(), |(_, v)| v.clone());
    if amd_takes_fsr4(&fg_chosen) && adapter_name.is_some_and(amd_fsr4_card) {
        effective.fg_type = "fsr4".to_owned();
        for (k, v) in menu.iter_mut() {
            if k == "VICTORY_MENU_FG_TYPE" {
                *v = "fsr4".to_owned();
            }
        }
        if fg_chosen == "fsr" {
            return Some("AMD card: FSR 3 frame generation needs DLSS, which AMD cards do not have; FSR 4 is used.");
        }
    }
    None
}

/// Adds the breakable glass alpha prepass (`cad3ecfdcdcf2a7d`) to
/// `VICTORY_LEAVE_OUT` on AMD cards unless `VICTORY_AMD_GLASS_PREPASS=1`
/// keeps it (Darner `8796899`, GPL-3.0-or-later). Guaranteed no-op on NVIDIA cards.
fn apply_amd_glass_prepass(s: &mut BTreeMap<String, String>, adapter_name: Option<&str>, keep_env: bool) {
    if !keep_env
        && s.get("VICTORY_AMD_GLASS_PREPASS").is_none_or(|v| v != "1")
        && adapter_name.is_some_and(amd_card)
    {
        let list = s.entry("VICTORY_LEAVE_OUT".to_owned()).or_default();
        *list = with_left_out(list, AMD_GLASS_PREPASS);
    }
}

/// The lines `NAME=value` of the menu's file (a leading byte-order mark, from a file saved by
/// hand, left out: with it the first line's name was refused).
pub(crate) fn parse_menu(text: &str) -> Vec<(String, String)> {
    text.strip_prefix('\u{FEFF}')
        .unwrap_or(text)
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .filter(|(k, _)| {
            k.starts_with("VICTORY_") && k.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        })
        .collect()
}

/// Whether an adapter is an NVIDIA RTX 20/30 card (including Turing/Ampere RTX
/// workstation cards). Kept for reference; `auto` no longer selects VFG on these
/// cards because NVIDIA `nvidia-vfx` 0.2.0.0 only ships Ada/Blackwell models.
#[allow(dead_code)]
fn vfg_auto_card(name: &str) -> bool {
    if victory_hle::streamline::dlss_framegen_card(name) {
        return false;
    }
    let upper = name.to_ascii_uppercase();
    if upper.contains("RADEON")
        || upper.contains("AMD")
        || upper.contains("INTEL")
        || upper.contains("GTX")
        || upper.contains("MX")
    {
        return false;
    }
    older_rtx(name)
        || upper.contains("QUADRO RTX")
        || upper.contains("TITAN RTX")
        || upper
            .split("RTX A")
            .nth(1)
            .is_some_and(|s| s.chars().next().is_some_and(|c| c.is_ascii_digit()))
}

/// The settings of a start and whether it is the Series S profile: the
/// options, what the menu saved over them (`menu`), `--set` over both.
/// `streamline`: the folder with NVIDIA's files, if there is one. `card8`: the
/// 8 GB profile's switches where it is on (`CARD8` where `card8_on`), else none.
#[cfg(test)]
fn settings(
    o: &Play,
    menu: &[(String, String)],
    streamline: Option<&Path>,
    card8: &[(&str, &str)],
) -> (BTreeMap<String, String>, bool) {
    settings_for(o, menu, streamline, card8, None, false)
}

#[cfg(test)]
fn settings_for(
    o: &Play,
    menu: &[(String, String)],
    streamline: Option<&Path>,
    card8: &[(&str, &str)],
    adapter_name: Option<&str>,
    has_vfg_files: bool,
) -> (BTreeMap<String, String>, bool) {
    settings_with(o, menu, streamline, card8, &[], adapter_name, has_vfg_files)
}

#[cfg(test)]
fn settings_with(
    o: &Play,
    menu: &[(String, String)],
    streamline: Option<&Path>,
    card8: &[(&str, &str)],
    ram16_auto: &[(&str, &str)],
    adapter_name: Option<&str>,
    has_vfg_files: bool,
) -> (BTreeMap<String, String>, bool) {
    let ram16_profile = ram16_profile_on(o, menu, None);
    settings_for_profile(o, menu, streamline, card8, ram16_auto, adapter_name, has_vfg_files, None, ram16_profile)
}

#[allow(clippy::too_many_arguments)]
fn settings_for_profile(
    o: &Play,
    menu: &[(String, String)],
    streamline: Option<&Path>,
    card8: &[(&str, &str)],
    ram16_auto: &[(&str, &str)],
    adapter_name: Option<&str>,
    _has_vfg_files: bool,
    card_mb: Option<u64>,
    ram16_profile: bool,
) -> (BTreeMap<String, String>, bool) {
    let saved = |k: &str| menu.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    let series_s = saved("VICTORY_MENU_CONSOLE").map_or(o.series_s || ram16_profile, |c| c == "series-s");
    let res = saved("VICTORY_MENU_RES").filter(|r| RESOLUTIONS.contains(r)).unwrap_or(&o.res);
    let mut dlss = saved("VICTORY_MENU_DLSS").filter(|d| DLSS_MODES.contains(d)).unwrap_or(&o.dlss);
    // Series S picture: the scene's size, which with DLSS on is its mode (the menu keeps the
    // two matched); not saved yet, it is the DLSS mode's. DLAA has none (`S_SIZES`): 720.
    let s_res = saved("VICTORY_MENU_S_RES")
        .and_then(|r| S_SIZES.iter().find(|(h, _)| *h == r))
        .or_else(|| S_SIZES.iter().find(|(_, m)| *m == dlss))
        .map_or("720", |(h, _)| *h);
    if series_s
        && dlss != "off"
        && let Some((_, mode)) = S_SIZES.iter().find(|(h, _)| *h == s_res)
    {
        dlss = *mode;
    }
    // 0: off; 2 to 6: that many frames shown for each one rendered (1, from an older file: 2).
    let (mut framegen, mut times) = if ram16_profile {
        (false, o.framegen.unwrap_or(2))
    } else {
        (o.framegen.is_some(), o.framegen.unwrap_or(2))
    };
    let framegen_ready = !ram16_profile && o.framegen_ready && !o.no_framegen_ready;
    if let Some(saved) = saved("VICTORY_MENU_FRAMEGEN") {
        let n = saved.parse::<u32>().ok().filter(|n| (1..=6).contains(n));
        framegen = n.is_some();
        if let Some(n) = n.filter(|n| *n >= 2) {
            times = n;
        }
    }
    let fg_type = saved("VICTORY_MENU_FG_TYPE").filter(|t| FG_TYPES.contains(t)).unwrap_or(&o.fg_type);
    let pc_fsr = fg_type == "fsr4";
    let fg_asked = framegen || framegen_ready;
    // `auto` uses DLSS Frame Generation where Streamline reports it supported (RTX 40/50,
    // or RTX 20/30 with user-modified NVIDIA SDK DLLs / MFG Unlocker) and falls back to
    // native AMD FSR 3 on stock RTX 20/30. NVIDIA Maxine VFG only ships Ada/Blackwell models,
    // so `auto` never hijacks RTX 20/30 to VFG; explicit `vfg` in F1 / `--fg-type vfg` remains available.
    let use_vfg = fg_type == "vfg";
    // AMD FidelityFX FSR 3 / FSR 4 frame generation generates at most one frame per rendered frame (2X max).
    // Cap before choosing VICTORY_TEXTURE_ROOM_PERCENT so FSR never gets the tighter 3X-6X DLSS budget.
    if matches!(fg_type, "fsr" | "fsr4") && framegen && times > 2 {
        times = 2;
    }
    let fps = saved("VICTORY_MENU_FPS")
        .and_then(|f| f.parse::<u32>().ok())
        .filter(|f| (1..=1000).contains(f))
        .unwrap_or(o.fps);

    let mut s: BTreeMap<String, String> = SETTINGS.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
    let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
    if !series_s {
        match res {
            "1440" => set("VICTORY_NATIVE_1440P", "1"),
            "1080to1440" => set("VICTORY_RENDER_1080P", "1"),
            _ => {}
        }
    }
    let (mut dlss_on, mut framegen_x) = (false, None);
    if pc_fsr {
        set("VICTORY_PC_FSR", "1");
        set("VICTORY_DLSS_MODE", if dlss == "off" { "quality" } else { dlss });
    }
    if !pc_fsr && dlss != "off"
        && let Some(dir) = streamline
    {
        dlss_on = true;
        set("VICTORY_DLSS", "1");
        set("VICTORY_DLSS_MODE", dlss);
        set("VICTORY_STREAMLINE_DIR", &dir.to_string_lossy());
        // Upscalings DLSS answers "out of VRAM" (a warning; 0-214 a run in
        // mode 3) kept, not thrown away for a stale frame.
        set("VICTORY_DLSS_VRAM_WARNING_KEPT", "1");
        if !use_vfg {
            if framegen {
                framegen_x = Some(times);
            } else if framegen_ready {
                framegen_x = Some(0); // ready, off
            }
            if let Some(x) = framegen_x {
                set("VICTORY_FRAMEGEN", "1");
                set("VICTORY_FRAMEGEN_X", &x.to_string());
                // Frame generation kept on while a movie plays inside an upscaled
                // scene: without it mode 3 had 0 presents of the world with frame
                // generation (an in-world movie kept it shut); with it 2x, 62-66
                // fps shown.
                set("VICTORY_MOVIE_GATE_SCENE", "1");
                // At 2x, raising the limit from 80 to 90 gave textures another GB on the RTX 4070.
                // The card stayed a GB under budget for seven minutes with two frames shown per render.
                let room = match x {
                    0 => "86",
                    2 => "90",
                    _ => "74",
                };
                set("VICTORY_TEXTURE_ROOM_PERCENT", room);
                // Mark as launcher-owned FG reserve so 16 GB+ GPUs stop double-subtracting
                // once Frame Gen is live (Darner `30dd75d`, GPL-3.0-or-later).
                set("VICTORY_FRAMEGEN_ROOM_RESERVE", "1");
            }
        }
    }
    // AMD FSR 3 frame generation, made ready as DLSS frame generation is: auto, the layer uses
    // it only where DLSS frame generation does not run (and on RTX 20/30 only when VFG files are
    // absent); fsr, DLSS frame generation is not asked.
    // The layer checks the files and the card and says at the start what runs and why not.
    // Only with DLSS on: it never runs without DLSS's upscaling, and made ready without it (the
    // title's FidelityFX then left with AMD's files) the title stopped during the boot screens
    // (0x80000003 at +0x2219650, or exit code 3; #331, #459: --no-framegen-ready avoided it).
    if (pc_fsr || dlss_on && !use_vfg && matches!(fg_type, "auto" | "fsr")) && fg_asked {
        set("VICTORY_FSR_FRAMEGEN", if pc_fsr { "4" } else { "1" });
        if matches!(fg_type, "fsr" | "fsr4") {
            s.remove("VICTORY_FRAMEGEN");
        }
        let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
        let x = *framegen_x.get_or_insert(if framegen { times } else { 0 });
        set("VICTORY_FRAMEGEN_X", &x.to_string());
        if !s.contains_key("VICTORY_TEXTURE_ROOM_PERCENT") {
            s.insert("VICTORY_TEXTURE_ROOM_PERCENT".to_owned(), if framegen { "80" } else { "86" }.to_owned());
            s.insert("VICTORY_FRAMEGEN_ROOM_RESERVE".to_owned(), "1".to_owned());
        }
    }
    if use_vfg {
        s.remove("VICTORY_FRAMEGEN");
        s.remove("VICTORY_FRAMEGEN_X");
        s.remove("VICTORY_FSR_FRAMEGEN");
        let x = if framegen { times } else { 0 };
        framegen_x = Some(x);
        s.insert("VICTORY_VFG_X".to_owned(), x.to_string());
        // Default VFG quality is Medium (1); menu / --set overrides below.
        s.insert("VICTORY_VFG_QUALITY".to_owned(), "1".to_owned());
    }
    if o.no_picture_fixes {
        for k in PICTURE_FIXES {
            s.remove(k);
        }
    }
    let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
    if o.low_water_light {
        set("VICTORY_WATER_LIGHT", "0");
    }
    set("VICTORY_FRAME_INTERVAL_US",&(1_000_000.0 / f64::from(fps)).round().to_string());
    // Never raise VICTORY_TEXTURE_ROOM_PERCENT upward (e.g., 4x MFG's 74 % -> CARD8's 80 % on RTX 5060 8 GB).
    apply_card8_settings(&mut s, card8);
    if ram16_profile {
        let no_dlss = adapter_name.is_some_and(card_without_dlss);
        let fg_on = (!no_dlss || pc_fsr)
            && (s.get("VICTORY_FRAMEGEN").is_some_and(|v| v == "1")
                || s.get("VICTORY_FSR_FRAMEGEN").is_some_and(|v| matches!(v.as_str(), "1" | "4"))
                || s.get("VICTORY_VFG_X").is_some_and(|v| v != "0"));
        apply_ram16_settings(&mut s, card_mb, !card8.is_empty(), fg_on);
    }
    for &(k, v) in ram16_auto {
        s.insert(k.to_owned(), v.to_owned());
    }
    for (k, v) in menu.iter().filter(|(k, _)| !k.starts_with("VICTORY_MENU_")) {
        if k == "VICTORY_TEXTURE_ROOM_PERCENT" {
            s.remove("VICTORY_FRAMEGEN_ROOM_RESERVE");
        }
        if v.is_empty() {
            s.remove(k);
        } else {
            s.insert(k.clone(), v.clone());
        }
    }
    // An explicit DLSS or FSR 3 choice must not be hijacked by a stale VICTORY_VFG_X
    // left in victory-settings.txt (explicit --set VICTORY_VFG_X=... in o.more still wins below).
    if matches!(fg_type, "dlss" | "fsr") {
        s.remove("VICTORY_VFG_X");
    }
    // When PC FidelityFX (`fsr4`) is selected, stale NVIDIA DLSS / DLSS-G / VFG
    // switches left in victory-settings.txt must not hijack or disable AMD FSR 4
    // (explicit `--set` overrides in `o.more` below still win).
    if pc_fsr {
        s.remove("VICTORY_DLSS");
        s.remove("VICTORY_FRAMEGEN");
        s.remove("VICTORY_VFG_X");
    }
    for (k, v) in o.more.iter().filter_map(|m| m.split_once('=')) {
        if k.trim() == "VICTORY_TEXTURE_ROOM_PERCENT" {
            s.remove("VICTORY_FRAMEGEN_ROOM_RESERVE");
        }
        s.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    // Keep VICTORY_UPLOAD_GUARD / VICTORY_PLACED_COPIED / VICTORY_THIN_UPLOAD_ORDER
    // strictly opt-in via victory-settings.txt or --set (do not auto-force on VICTORY_HW_RT=1,
    // avoiding SetPredication GPU bubbles, submit-thread batch stalls, and extra twin copies).
    // The title's shipping upscaler cannot produce the patched 1440p target.
    // VFG consumes finished frames and cannot provide that missing upscale.
    let native_vfg = use_vfg && !s.get("VICTORY_DLSS").is_some_and(|v| v == "1");
    let series_s = series_s || native_vfg;
    if native_vfg {
        s.remove("VICTORY_NATIVE_1440P");
        s.remove("VICTORY_RENDER_1080P");
    }
    // For the menu: what it shows as the current choices.
    let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
    set("VICTORY_MENU_CONSOLE", if series_s { "series-s" } else { "series-x" });
    set("VICTORY_MENU_RES", res);
    set("VICTORY_MENU_S_RES", if dlss_on || pc_fsr { s_res } else { "720" });
    set("VICTORY_MENU_DLSS", if dlss_on { dlss } else if pc_fsr { if dlss == "off" { "quality" } else { dlss } } else { "off" });
    let menu_framegen = if pc_fsr && framegen { times } else { framegen_x.unwrap_or(0) };
    set("VICTORY_MENU_FRAMEGEN", &menu_framegen.to_string());
    set("VICTORY_MENU_FG_TYPE", fg_type);
    set("VICTORY_MENU_FPS", &fps.to_string());
    (s, series_s)
}

/// `year-month-day-hour-minute-second` (UTC) of `seconds` since 1970.
fn stamp(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // (Howard Hinnant's civil-from-days.)
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}{month:02}{day:02}-{:02}{:02}{:02}", rest / 3600, rest % 3600 / 60, rest % 60)
}

/// A new log file's name under `logs`, the ten newest of ours kept. The
/// process id is part of it: two starts in one second (a test beside a
/// player's own start, 2026-11-26) had the same name, and one of them was
/// left without a log.
fn log_file(logs: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(logs).with_context(|| format!("creating {}", logs.display()))?;
    let mut old: Vec<PathBuf> = std::fs::read_dir(logs)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        // ("play-": the name before 2026-11-27; it sorts first, so goes first.)
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(LOG_PREFIX) || n.to_string_lossy().starts_with("play-")))
        // (Logs only: a run's last-submissions file is not one of the ten.)
        .filter(|p| p.extension().is_some_and(|e| e == "log"))
        .collect();
    old.sort();
    for gone in old.iter().rev().skip(9) {
        let _ = std::fs::remove_file(gone);
        // The run's last-submissions file goes with its log (`VICTORY_LAST_FILE=1`).
        let _ = std::fs::remove_file(last_file_of(gone));
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    Ok(logs.join(format!("{LOG_PREFIX}{}-{}.log", stamp(now), std::process::id())))
}

/// The last-submissions file a run with `VICTORY_LAST_FILE=1` writes beside
/// its log `log` (`<log name>.last.txt`, victory-gpu's `host/last_file.rs`).
fn last_file_of(log: &Path) -> PathBuf {
    let mut name = log.file_stem().unwrap_or_default().to_os_string();
    name.push(".last.txt");
    log.with_file_name(name)
}

/// The start of the built-in launcher's log names (scripts\play-foxhound.ps1's
/// are `victory-nvidia-<date>-<time>.log`, kept apart from these).
const LOG_PREFIX: &str = "victory-nvidia-play-";

/// Runs the fetcher: NVIDIA's files from NVIDIA's GitHub into `to`.
fn fetch(to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    let script = to.join("get-nvidia-sdks.ps1");
    std::fs::write(&script, FETCH).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell")?;
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status.success() && has_streamline(&to.join("Streamline").join("bin").join("x64")),
        "NVIDIA's files did not arrive (see above); the title runs without DLSS and frame generation"
    );
    Ok(())
}

/// `victory get-dlss`.
pub(crate) fn get_dlss() -> Result<()> {
    let to = nvidia_home()?;
    let _ = std::fs::remove_file(to.join("declined"));
    fetch(&to)
}

/// Runs the official NVIDIA VFG fetcher (`nvidia-vfx` 0.2.0.0) into `to`.
fn fetch_vfg(to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    let script = to.join("get-nvidia-vfg.ps1");
    std::fs::write(&script, FETCH_VFG).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell")?;
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status.success() && has_vfg(to),
        "NVIDIA VFG files did not arrive (see above); the game runs without VFG"
    );
    Ok(())
}

/// `victory get-vfg`.
pub(crate) fn get_vfg() -> Result<()> {
    let to = vfg_home()?;
    fetch_vfg(&to)
}

/// Asks once, at a start without NVIDIA's files, whether to fetch them.
/// `picked`: DLSS was turned on in the F1 menu, which says they are fetched at
/// the next start: they are, without asking, also after an earlier "no"
/// (players who said no and later picked DLSS in F1 saw it turn off again at
/// every start, #514).
fn offer_dlss(picked: bool) {
    let Ok(to) = nvidia_home() else { return };
    if picked {
        println!("DLSS was picked in the F1 menu: fetching NVIDIA's DLSS and frame generation files from");
        println!("github.com/NVIDIA-RTX/Streamline (NVIDIA's own, under NVIDIA's licences; about 70 MB, once).");
        let _ = std::fs::remove_file(to.join("declined"));
        if let Err(e) = fetch(&to) {
            println!("{e:#}");
        }
        return;
    }
    let declined = to.join("declined");
    if declined.exists() || !std::io::stdin().is_terminal() {
        println!("No NVIDIA files: running without DLSS and frame generation (`victory get-dlss` fetches them).");
        return;
    }
    println!("NVIDIA's DLSS and frame generation files are not on this PC yet. They are NVIDIA's own,");
    println!("under NVIDIA's licences, and come from github.com/NVIDIA-RTX/Streamline (about 70 MB, once).");
    print!("Download them now? [Y/n] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    if answer.trim().to_ascii_lowercase().starts_with('n') {
        let _ = std::fs::create_dir_all(&to);
        let _ = std::fs::write(&declined, "asked once; `victory get-dlss` fetches them\r\n");
        println!("Not downloaded. `victory get-dlss` does it later; the title runs with its own upscaling.");
    } else if let Err(e) = fetch(&to) {
        println!("{e:#}");
    }
}

/// Runs the AMD fetcher: AMD's FidelityFX FSR 3.1 / FSR 4 upscaler and FSR 3 /
/// FSR 4 frame generation files from AMD's GitHub into `to` (Darner `847e6e2`,
/// GPL-3.0-or-later).
fn fetch_fsr(to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    let script = to.join("get-amd-fsr.ps1");
    std::fs::write(&script, FETCH_FSR).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell")?;
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status.success() && has_fsr(to) && has_pc_fsr(to),
        "AMD's files did not arrive (see above); the title runs without PC FSR upscaling and frame generation"
    );
    Ok(())
}

/// `victory get-fsr`.
pub(crate) fn get_fsr() -> Result<()> {
    let to = amd_home()?;
    let _ = std::fs::remove_file(to.join("declined"));
    fetch_fsr(&to)
}

/// Asks once, at a start that would use AMD PC FSR upscaling or FSR 3 / FSR 4
/// frame generation without AMD's files, whether to fetch them (Darner `847e6e2`
/// / `88ce642`, GPL-3.0-or-later).
fn offer_fsr(card: &str, uses_pc_fsr: bool) {
    let Ok(to) = amd_home() else { return };
    let declined = to.join("declined");
    if declined.exists() || !std::io::stdin().is_terminal() {
        if uses_pc_fsr {
            println!("No AMD FidelityFX FSR files: PC FSR upscaling and frame generation stay off (`victory get-fsr` fetches them).");
        } else {
            println!("No AMD FSR 3 files: frame generation stays off on this card (`victory get-fsr` fetches them).");
        }
        return;
    }
    if uses_pc_fsr {
        println!("AMD FidelityFX PC FSR 3.1 / FSR 4 upscaling and frame generation files are not on this PC yet.");
    } else if card.is_empty() {
        println!("FSR 3 frame generation is chosen, and AMD's files for it are not on this PC yet.");
    } else {
        println!("This card ({card}) has no DLSS frame generation (it needs an RTX 40 or later), but AMD's");
        println!("FSR 3 frame generation runs on it (2x). AMD's files for it are not on this PC yet.");
    }
    println!("They are AMD's own, under AMD's licence, and come from github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK");
    println!("(about 85 MB, once, with both the FSR 3.1 / FSR 4 upscaler and FSR 3 / FSR 4 frame generation).");
    print!("Download them now? [Y/n] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    if answer.trim().to_ascii_lowercase().starts_with('n') {
        let _ = std::fs::create_dir_all(&to);
        let _ = std::fs::write(&declined, "asked once; `victory get-fsr` fetches them\r\n");
        println!("Not downloaded. `victory get-fsr` does it later; the title runs without AMD FSR upscaling/frame generation.");
    } else if let Err(e) = fetch_fsr(&to) {
        println!("{e:#}");
    }
}

/// `scripts\get-mfg-unlocker.ps1`, run by Windows PowerShell.
const FETCH_MFG: &str = include_str!("../../../scripts/get-mfg-unlocker.ps1");

/// The mod's DLL, under its own name: loaded by this program (main.rs, [`load_mfg`]), not by
/// Windows in place of one of its own, so nothing is renamed or put beside the game.
const MFG_DLL: &str = "MFGUnlocker.dll";

/// Where `victory get-mfg` puts MFG Unlocker.
fn mfg_home() -> Result<PathBuf> {
    Ok(home()?.join("mfg-unlocker"))
}

/// A GeForce RTX of the 20 or 30 series ("NVIDIA GeForce RTX 3080", "... RTX 2060 SUPER"): DLSS
/// runs, DLSS Frame Generation only with MFG Unlocker.
fn older_rtx(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    let Some(at) = name.find("RTX") else { return false };
    let model: String = name[at + 3..].trim_start().chars().take_while(char::is_ascii_digit).collect();
    model.len() == 4 && (model.starts_with("20") || model.starts_with("30"))
}

/// Runs the fetcher: MFG Unlocker from its author's GitHub release into `to`.
fn fetch_mfg(to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    let script = to.join("get-mfg-unlocker.ps1");
    std::fs::write(&script, FETCH_MFG).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell")?;
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status.success() && to.join(MFG_DLL).is_file(),
        "MFG Unlocker did not arrive (see above); the game runs without it"
    );
    Ok(())
}

/// `victory get-mfg`: fetches it (F1's MFG UNLOCKER turns it on).
pub(crate) fn get_mfg() -> Result<()> {
    let to = mfg_home()?;
    let _ = std::fs::remove_file(to.join("declined"));
    fetch_mfg(&to)?;
    println!("Turn it on in the game: F1, MFG UNLOCKER, ON (or `victory play --set VICTORY_MFG_UNLOCKER=1`).");
    Ok(())
}

/// Asks once, on an RTX 20 or 30 card, whether to turn MFG Unlocker on. No is the default: it is
/// someone else's mod, NVIDIA does not support what it does, and it was not tested here.
/// `true`: turned on (saved in `menu_file`, as the F1 menu would).
fn offer_mfg(card: &str, menu_file: &Path) -> bool {
    let Ok(to) = mfg_home() else { return false };
    let declined = to.join("declined");
    if declined.exists() || !std::io::stdin().is_terminal() {
        return false;
    }
    println!("This card ({card}) runs DLSS, but NVIDIA's DLSS frame generation only on RTX 40 and later.");
    println!("MFG Unlocker, someone else's mod (github.com/dashdogy/MFG-Unlocker, MIT licence, about 5 MB),");
    println!("unlocks it on RTX 20 and 30 cards. NVIDIA does not support that, and it was not tested with");
    println!("this game. On, it is downloaded now and at every start loaded by victory.exe; F1, MFG UNLOCKER");
    println!("turns it off again. Off, the game uses AMD's FSR 3 frame generation (2x) on this card.");
    print!("Turn MFG Unlocker on? [y/N] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    let _ = std::fs::create_dir_all(&to);
    if !answer.trim().to_ascii_lowercase().starts_with('y') {
        let _ = std::fs::write(&declined, "asked once; F1, MFG UNLOCKER turns it on\r\n");
        println!("Left off. F1, MFG UNLOCKER turns it on later.");
        return false;
    }
    let mut text = std::fs::read_to_string(menu_file).unwrap_or_default();
    if !text.is_empty() && !text.ends_with('\n') {
        text.push_str("\r\n");
    }
    text.push_str("VICTORY_MFG_UNLOCKER=1\r\n");
    if let Err(e) = std::fs::write(menu_file, text) {
        println!("Could not save the choice ({e}); on for this start only.");
    }
    true
}

/// With MFG Unlocker on: the DLL, fetched first where it is missing (no question: turning it on
/// was the choice). `None`: not there (the reason said).
fn mfg_dll() -> Option<PathBuf> {
    let to = mfg_home().ok()?;
    let dll = to.join(MFG_DLL);
    if !dll.is_file() {
        println!("MFG UNLOCKER is on and not on this PC yet: downloading it.");
        if let Err(e) = fetch_mfg(&to) {
            println!("{e:#}");
            return None;
        }
    }
    Some(dll)
}

/// Resolves `MFGUnlocker.dll` when explicitly enabled (`VICTORY_MFG_UNLOCKER_DLL`,
/// or `VICTORY_MFG_UNLOCKER=1` with the already-downloaded DLL in `%LOCALAPPDATA%\victory\mfg-unlocker`).
fn resolve_mfg_dll_for_load(
    env_dll: Option<PathBuf>,
    env_enabled: Option<&str>,
    home_dir: Option<PathBuf>,
) -> Option<PathBuf> {
    if let Some(dll) = env_dll.filter(|p| !p.as_os_str().is_empty()) {
        return Some(dll);
    }
    if env_enabled.is_some_and(|v| v.trim() == "1") {
        let candidate = home_dir?.join("mfg-unlocker").join(MFG_DLL);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Loads MFG Unlocker (`VICTORY_MFG_UNLOCKER_DLL`, set by [`prepare`] or `play-foxhound.ps1`
/// with the option on, or `VICTORY_MFG_UNLOCKER=1` if already downloaded) into this process,
/// before the layer makes its device or loads Streamline: it wraps NVIDIA's frame generation
/// from there, as it would loaded by Windows in place of `winmm.dll`. It writes its own logs
/// and settings (`RTXMFG-...`) beside the program; Backspace opens its menu.
pub(crate) fn load_mfg() {
    let Some(dll) = resolve_mfg_dll_for_load(
        std::env::var_os("VICTORY_MFG_UNLOCKER_DLL").map(PathBuf::from),
        std::env::var("VICTORY_MFG_UNLOCKER").ok().as_deref(),
        home().ok(),
    ) else {
        return;
    };
    match victory_hle::streamline::load_mod("MFG Unlocker (F1, MFG UNLOCKER)", &dll) {
        Ok(()) => println!("MFG Unlocker loaded ({}). Backspace opens its menu.", dll.display()),
        Err(code) => println!("MFG Unlocker did not load (Windows error {code}): running without it."),
    }
}

/// `D3D12` beside this program: where Windows looks for Microsoft's newer
/// Direct3D 12 runtime (main.rs's `D3D12SDKPath`).
fn d3d12_dir() -> Result<PathBuf> {
    let program = std::env::current_exe().context("this program's own path")?;
    Ok(program.parent().map(Path::to_path_buf).unwrap_or_default().join("D3D12"))
}

/// Give each probe process the game adapter override, preserving the inherited choice when absent.
fn shader_model_command(program: &Path, adapter: Option<&str>) -> std::process::Command {
    let mut command = std::process::Command::new(program);
    command.arg("shader-model").env_remove("VICTORY_LOG_FILE");
    if let Some(name) = adapter {
        command.env("VICTORY_ADAPTER", name);
    }
    command
}

/// The highest shader model the selected game GPU runs, asked by a process of our
/// own (`victory shader-model`: a process keeps the first Direct3D 12 runtime
/// it loads, and this one is yet to choose). `None`: no answer.
fn shader_model(adapter: Option<&str>) -> Option<(u32, u32)> {
    let program = std::env::current_exe().ok()?;
    let out = shader_model_command(&program, adapter)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let (major, minor) = text.lines().rev().find_map(|l| l.trim().split_once('.'))?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// Runs the fetcher: Microsoft's D3D12Core.dll from nuget.org into `to`.
fn fetch_d3d12(to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {} (beside victory.exe)", to.display()))?;
    let script = std::env::temp_dir().join(format!("victory-get-d3d12-{}.ps1", std::process::id()));
    std::fs::write(&script, FETCH_D3D12).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell")?;
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status.success() && to.join("D3D12Core.dll").is_file(),
        "Microsoft's Direct3D 12 runtime did not arrive (see above)"
    );
    Ok(())
}

/// `victory get-d3d12`.
pub(crate) fn get_d3d12() -> Result<()> {
    fetch_d3d12(&d3d12_dir()?)
}

/// Makes sure the GPU runs the translated shaders' model (6.6) before the
/// title starts: where Windows' own Direct3D 12 does not (Windows 10),
/// Microsoft's newer runtime is fetched beside this program, after asking.
/// Below 6.6 every pipeline is refused and the title closes within seconds,
/// so a start that still cannot run it stops here, saying why.
///
/// On Windows 10 the runtime is fetched even where its own reports 6.6 or
/// more (an up-to-date driver says 6.8): Windows 10's own Direct3D 12
/// refuses the root signatures the translated shaders need (descriptor
/// heaps indexed directly), and the title closed a second after its first
/// frame (2026-11-27, Windows 10 21H2 LTSC with an RTX 4060, issue #290;
/// #123 and discussion #186 found the same refusal).
///
/// Under Wine and Proton nothing is checked or fetched: Wine says Windows 10,
/// but its Direct3D 12 is vkd3d-proton, which never loads Microsoft's
/// D3D12Core.dll and takes those root signatures (and the fetcher needs a
/// PowerShell that Proton does not have, so it asked at every start).
fn check_shader_model(adapter: Option<&str>) -> Result<()> {
    if crate::on_wine() {
        return Ok(());
    }
    let needed = victory_hle::streamline::SHADER_MODEL_NEEDED;
    let Some(found) = shader_model(adapter) else { return Ok(()) };
    let to = d3d12_dir()?;
    let had = to.join("D3D12Core.dll").is_file();
    let windows_10 = !had && crate::windows_build().is_some_and(|build| build < 22000);
    if found >= needed && !windows_10 {
        return Ok(());
    }
    if !had {
        if found < needed {
            println!("This PC's Direct3D 12 runs shader model {}.{}, and the game's translated shaders need 6.6.", found.0, found.1);
            println!("Windows 10's own Direct3D 12 stops at 6.5; Microsoft's newer runtime (the D3D12 Agility SDK)");
            println!("runs 6.6.");
        } else {
            println!("This is Windows 10: its own Direct3D 12 refuses root signatures the game's translated shaders");
            println!("need, and the game would close at the start. Microsoft's newer runtime (the D3D12 Agility SDK)");
            println!("takes them.");
        }
        println!("It is Microsoft's own, under Microsoft's licence, from nuget.org (about 22 MB, once),");
        println!("and goes into {}.", to.display());
        let yes = if std::io::stdin().is_terminal() {
            print!("Download it now? [Y/n] ");
            let _ = std::io::stdout().flush();
            let mut answer = String::new();
            let _ = std::io::stdin().read_line(&mut answer);
            !answer.trim().to_ascii_lowercase().starts_with('n')
        } else {
            true
        };
        if yes {
            match fetch_d3d12(&to) {
                Ok(()) => {
                    // This process is yet to load Direct3D 12: it asks for the file now there.
                    crate::match_d3d12_core();
                    match shader_model(adapter) {
                        Some(now) if now >= needed => {
                            println!("Shader model {}.{} with Microsoft's runtime. Starting the game.", now.0, now.1);
                            return Ok(());
                        }
                        now => {
                            let now = now.unwrap_or(found);
                            println!("With Microsoft's runtime the GPU still runs shader model {}.{}.", now.0, now.1);
                        }
                    }
                }
                Err(e) => println!("{e:#}"),
            }
        }
    }
    if found >= needed {
        println!("Starting with Windows 10's own Direct3D 12: the game may close at the start.");
        println!("`victory get-d3d12` fetches Microsoft's newer runtime later.");
        return Ok(());
    }
    let now = shader_model(adapter).unwrap_or(found);
    anyhow::bail!(
        "this PC's Direct3D 12 runs shader model {}.{}, and the game needs 6.6: every shader would be \
         refused and the game would close at once. {}",
        now.0,
        now.1,
        if to.join("D3D12Core.dll").is_file() {
            runtime_in_place_advice(crate::windows_build())
        } else {
            "`victory get-d3d12` fetches Microsoft's newer runtime into D3D12 beside victory.exe; \
             or use Windows 11"
                .to_owned()
        }
    )
}

/// What to do when Microsoft's runtime is beside victory.exe and the card still runs below 6.6,
/// on Windows `build`. Windows 10 loads that runtime only from version 1909 with its updates
/// (build 18363.1350, or 19041.789 for 2004 and 20H2; Microsoft's "Getting started with the
/// Agility SDK"), so there an older Windows is as likely as the driver: #1035 had the runtime
/// fetched and still 6.5, on a card whose driver runs 6.8.
fn runtime_in_place_advice(build: Option<u32>) -> String {
    match build {
        Some(build) if build < 22000 => format!(
            "Microsoft's newer runtime is in place (D3D12 beside victory.exe), and this Windows 10 \
             (build {build}) did not take it. Windows 10 loads it from version 1909 with its updates \
             (build 18363.1350, or 19041.789 for 2004 and 20H2; 1809 and LTSC 2019 not at all): \
             update Windows (Windows Update), or the graphics driver"
        ),
        _ => "Microsoft's newer runtime is in place (D3D12 beside victory.exe), so it is the graphics \
              driver: update it, or use Windows 11"
            .to_owned(),
    }
}

/// DLLs beside this program under the names of Windows' own that it loads (a
/// mod's proxy: MFG Unlocker as `winmm.dll` unlocks DLSS Frame Generation on
/// RTX 20 and 30 cards), for the log: a report then says what else ran.
fn mod_dlls(here: &Path) -> Vec<String> {
    const NAMES: [&str; 7] = ["winmm.dll", "version.dll", "dxgi.dll", "d3d12.dll", "xinput1_4.dll", "dinput8.dll", "winhttp.dll"];
    NAMES.iter().filter(|n| here.join(n).is_file()).map(|n| (*n).to_owned()).collect()
}

/// How long the first start of a new victory.exe plays before it restarts,
/// counted from the first frame of the game's world (100 draws or more).
const WARMUP_SECONDS: u32 = 10;

/// The file that says this victory.exe (its bytes) had its warm-up start:
/// `%LOCALAPPDATA%\victory\warmed\<hash>`. `None`: the exe could not be read.
fn warmup_mark(home: &Path, program: &Path) -> Option<PathBuf> {
    let bytes = std::fs::read(program).ok()?;
    let hash = blake3::hash(&bytes).to_hex();
    Some(home.join("warmed").join(&hash.as_str()[..16]))
}

/// What a start needs once its settings are in the environment.
pub(crate) struct Ready {
    pub(crate) exe: PathBuf,
    pub(crate) series_s: bool,
}

/// Finds the title, puts the settings into the environment and names the
/// log file (`VICTORY_LOG_FILE`). Called first thing, before any thread of
/// ours is started and before logging is set up.
pub(crate) fn prepare(o: &Play) -> Result<Ready> {
    let program = std::env::current_exe().context("this program's own path")?;
    let here = program.parent().map(Path::to_path_buf).unwrap_or_default();
    let exe = match &o.exe {
        Some(exe) => exe.clone(),
        None => [here.join(GAME), PathBuf::from(GAME)].into_iter().find(|p| p.is_file()).with_context(|| {
            format!(
                "no {GAME} beside this program ({}): put the program into your own dump's folder, \
                 or name the title's executable (`victory play <path to {GAME}>`)",
                here.display()
            )
        })?,
    };
    anyhow::ensure!(exe.is_file(), "no {}", exe.display());
    let exe =
        std::fs::canonicalize(&exe).map_or(exe, |canonical| without_verbatim_prefix(&canonical));

    let home = home()?;
    let menu_file = home.join("victory-settings.txt");
    let mut menu = parse_menu(&std::fs::read_to_string(&menu_file).unwrap_or_default());
    check_shader_model(named_adapter(o, &menu).as_deref())?;
    std::fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
    // Resolve the card the game will take atomically (name + own memory from the SAME adapter):
    // apply any VICTORY_ADAPTER named by --set or the menu first, even when --no-card-8gb is set.
    if let Some(name) = named_adapter(o, &menu) {
        // SAFETY: as below, before any thread of ours is started.
        unsafe { std::env::set_var("VICTORY_ADAPTER", name) };
    }
    let selected = selected_card();
    let card_name = selected.as_ref().map(|(name, _)| name.clone());
    let card_mb = if o.no_card_8gb { None } else { selected.as_ref().and_then(|(_, mb)| *mb) };
    let mut effective = o.clone();
    if let Some(note) = apply_amd_fsr4_choice(&mut effective, &mut menu, card_name.as_deref()) {
        println!("{note}");
    }
    let ram16_env = std::env::var("VICTORY_RAM16_PROFILE").ok();
    let ram16_profile = ram16_profile_on(&effective, &menu, ram16_env.as_deref());
    let (planned, _) = settings_for_profile(
        &effective,
        &menu,
        Some(Path::new(".")),
        &[],
        &[],
        card_name.as_deref(),
        false,
        card_mb,
        ram16_profile,
    );
    let uses_pc_fsr = planned.get("VICTORY_PC_FSR").is_some_and(|v| v == "1");
    let picked = menu.iter().rev().find(|(k, _)| k == "VICTORY_MENU_DLSS").map(|(_, v)| v.as_str());
    if !uses_pc_fsr && picked.unwrap_or(effective.dlss.as_str()) != "off" && streamline_dir(&effective, &menu, &here).is_none() {
        offer_dlss(picked.is_some_and(|d| DLSS_MODES.contains(&d)));
    }
    let streamline = streamline_dir(&effective, &menu, &here);
    let card8 = card8_on(&effective, card_mb);
    let ram_mb = total_ram_mb();
    let ram16_auto = ram16_auto_on(&effective, ram_mb);
    let vfg_found = vfg_dir(&here);
    let (mut s, series_s) = settings_for_profile(
        &effective,
        &menu,
        streamline.as_deref(),
        if card8 { CARD8 } else { &[] },
        if ram16_auto { RAM16_AUTO } else { &[] },
        card_name.as_deref(),
        vfg_found.is_some(),
        card_mb,
        ram16_profile,
    );
    if ram16_profile {
        let room = s.get("VICTORY_TEXTURE_ROOM_PERCENT").map_or("auto".to_owned(), |v| format!("{v}%"));
        let bar = s.get("VICTORY_WINDOWS_BAR_MB").map_or("0", String::as_str);
        let workers = s.get("VICTORY_PIPELINE_WORKERS").map_or("6", String::as_str);
        println!("The 16 GB RAM profile is on (Series S, adaptive VRAM/BAR balance: room={room}, bar={bar} MB, workers={workers}).");
    }
    if let Some(line) = card8_line(o, card_mb, CARD8.is_empty()) {
        println!("{line}");
    }
    if let Some(line) = ram16_auto_line(o, ram_mb) {
        println!("{line}");
    }
    // Mouse and keyboard (F1, MOUSE AND KEYBOARD; ItsMK1/VIctory-MnK-patches, GPL-3.0): the
    // bindings in `bindings.ini` here, written with the defaults the first time; a
    // VICTORY_MNK_BINDINGS already set (--set) names another file.
    if s.get("VICTORY_MNK").is_some_and(|v| v == "1") && !s.contains_key("VICTORY_MNK_BINDINGS") {
        let file = home.join("bindings.ini");
        if !file.is_file() {
            let _ = std::fs::write(&file, MNK_BINDINGS);
        }
        if file.is_file() {
            println!("mouse/keyboard on: keys and sensitivity in {}", file.display());
            s.insert("VICTORY_MNK_BINDINGS".to_owned(), file.to_string_lossy().into_owned());
        }
    }
    // FSR 3 / PC FSR 4: AMD's files, asked for only where they would be used.
    if s.contains_key("VICTORY_FSR_FRAMEGEN") || uses_pc_fsr {
        if fidelityfx_dir(&here, uses_pc_fsr).is_none() {
            let chosen = s.get("VICTORY_MENU_FG_TYPE").is_some_and(|t| matches!(t.as_str(), "fsr" | "fsr4"));
            let card = card_name.as_deref().unwrap_or_default();
            if uses_pc_fsr || chosen || !victory_hle::streamline::dlss_framegen_card(card) {
                offer_fsr(if chosen || uses_pc_fsr { "" } else { card }, uses_pc_fsr);
            }
        }
        if let Some(dir) = fidelityfx_dir(&here, uses_pc_fsr) {
            s.insert("VICTORY_FIDELITYFX_DIR".to_owned(), dir.to_string_lossy().into_owned());
        }
    }
    // The breakable glass's alpha prepass (pixel cad3ecfdcdcf2a7d, with vertex 4afb138ba2e54313)
    // is left out on AMD cards: AMD's shader compiler faulted building its pipeline at start
    // (Darner `8796899`, GPL-3.0-or-later). VICTORY_AMD_GLASS_PREPASS=1 keeps it.
    apply_amd_glass_prepass(
        &mut s,
        card_name.as_deref(),
        std::env::var_os("VICTORY_AMD_GLASS_PREPASS").is_some_and(|v| v == "1"),
    );
    // On AMD cards, enable the existing buffer-size handle workaround unless explicitly set
    // (matches scripts/play-foxhound.ps1; never set on NVIDIA cards).
    if card_name.as_deref().is_some_and(amd_card)
        && !s.contains_key("VICTORY_AMD_SIZE_HANDLE")
        && std::env::var_os("VICTORY_AMD_SIZE_HANDLE").is_none()
    {
        s.insert("VICTORY_AMD_SIZE_HANDLE".to_owned(), "1".to_owned());
    }
    if s.contains_key("VICTORY_VFG_X") {
        if let Some(dir) = vfg_dir(&here) {
            s.entry("VICTORY_VFG_RUNTIME".to_owned())
                .or_insert_with(|| dir.to_string_lossy().into_owned());
        } else {
            println!("No NVIDIA VFG runtime files found (`victory get-vfg` or Get-NVIDIA-VFG.cmd fetches official nvidia-vfx 0.2.0.0, ~210 MB).");
        }
    }
    // MFG Unlocker (F1, MFG UNLOCKER): DLSS frame generation on RTX 20 and 30 cards. Asked once
    // on such a card with DLSS on, where the choice was never made and no mod DLL is beside us.
    let mods = mod_dlls(&here);
    if s.contains_key("VICTORY_DLSS")
        && !menu.iter().any(|(k, _)| k == "VICTORY_MFG_UNLOCKER")
        && !s.contains_key("VICTORY_MFG_UNLOCKER")
        && mods.is_empty()
        && let Some(card) = card_name.as_deref().filter(|c| older_rtx(c))
        && offer_mfg(card, &menu_file)
    {
        s.insert("VICTORY_MFG_UNLOCKER".to_owned(), "1".to_owned());
    }
    if s.get("VICTORY_MFG_UNLOCKER").is_some_and(|v| v == "1")
        && let Some(dll) = mfg_dll()
    {
        s.insert("VICTORY_MFG_UNLOCKER_DLL".to_owned(), dll.to_string_lossy().into_owned());
    }
    // The first start of this victory.exe (no mark for its bytes yet): the game plays a little
    // and starts again by itself (crates\victory-gpu\src\host\menu.rs, `warmup`), since a new
    // exe's first run stays at about 14 fps. `--set VICTORY_WARMUP_RESTART=0`: not done.
    // Only with DLSS Frame Generation ready or on: its swap chain (Streamline's) is what held
    // a first run at 14 fps (#515, #574); without it a first run plays at full speed.
    if !s.contains_key("VICTORY_WARMUP_RESTART")
        && s.get("VICTORY_FRAMEGEN").is_some_and(|v| v == "1")
        && let Some(mark) = warmup_mark(&home, &program)
        && !mark.exists()
    {
        println!("First start of this version of victory.exe: the game restarts by itself {WARMUP_SECONDS} seconds after it");
        println!("loads into the game (press A at the title screen), once (a new version's first run otherwise stays at about 14 fps).");
        s.insert("VICTORY_WARMUP_RESTART".to_owned(), WARMUP_SECONDS.to_string());
        s.insert("VICTORY_WARMUP_MARK".to_owned(), mark.to_string_lossy().into_owned());
    }
    // Where the menu saves, and how it starts the title again: with this start's options.
    s.insert("VICTORY_MENU_FILE".to_owned(), menu_file.to_string_lossy().into_owned());
    s.insert("VICTORY_MENU_PLAY".to_owned(), program.to_string_lossy().into_owned());
    s.insert("VICTORY_MENU_ARGS".to_owned(), restart_args(o, &exe));
    let log = log_file(&home.join("logs"))?;
    let console = if series_s { "series-s" } else { "series-x" };
    let line: Vec<String> = s.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mods_line = if mods.is_empty() {
        String::new()
    } else {
        println!("Beside this program, loaded in its place by Windows: {} (a mod, e.g. MFG Unlocker).", mods.join(", "));
        format!("# beside victory.exe (mods, loaded instead of Windows' own): {}\n", mods.join(" "))
    };
    std::fs::write(&log, format!("# console={console} build=release switches: {}\n{mods_line}", line.join(" ")))
        .with_context(|| format!("writing {}", log.display()))?;
    println!("Log: {}", log.display());
    s.insert("VICTORY_LOG_FILE".to_owned(), log.to_string_lossy().into_owned());

    let leftover: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| k.starts_with("VICTORY_") && !KEPT.contains(&k.as_str()))
        .collect();
    // SAFETY: the first thing this process does: no other thread of ours runs yet.
    unsafe {
        for k in leftover {
            std::env::remove_var(k);
        }
        for (k, v) in &s {
            std::env::set_var(k, v);
        }
    }
    Ok(Ready { exe, series_s })
}

/// A PowerShell word holding `text` as it is.
fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

/// The arguments the warm-up and the F1 menu's restarts start the title
/// again with (`VICTORY_MENU_ARGS`, after `& '<victory.exe>'` in PowerShell):
/// this start's own options, so those given on the command line (`--series-s`,
/// `--dlss`, `--framegen`, `--set` ...) are kept. Values saved in the F1 menu
/// still win over them, as at every start. A preload is not asked again.
fn restart_args(o: &Play, exe: &Path) -> String {
    let mut args = vec!["play".to_owned(), quoted(&exe.to_string_lossy())];
    if o.series_s {
        args.push("--series-s".to_owned());
    }
    args.extend(["--res".to_owned(), quoted(&o.res), "--dlss".to_owned(), quoted(&o.dlss)]);
    if let Some(x) = o.framegen {
        args.extend(["--framegen".to_owned(), x.to_string()]);
    }
    if o.framegen_ready && !o.no_framegen_ready {
        args.push("--framegen-ready".to_owned());
    }
    args.extend(["--fg-type".to_owned(), quoted(&o.fg_type), "--fps".to_owned(), o.fps.to_string()]);
    if o.no_card_8gb {
        args.push("--no-card-8gb".to_owned());
    } else if o.card_8gb {
        args.push("--card-8gb".to_owned());
    }
    if o.no_ram_16gb {
        args.push("--no-ram-16gb".to_owned());
    } else if o.ram_16gb {
        args.push("--ram-16gb".to_owned());
    }
    if o.ram16 {
        args.push("--ram16".to_owned());
    }
    if o.no_picture_fixes {
        args.push("--no-picture-fixes".to_owned());
    }
    if o.low_water_light {
        args.push("--low-water-light".to_owned());
    }
    for more in &o.more {
        args.extend(["--set".to_owned(), quoted(more)]);
    }
    args.join(" ")
}

/// After a start that went wrong in a window of its own (a double click):
/// the text stays until a key is pressed.
pub(crate) fn hold_window() {
    if std::io::stdin().is_terminal() {
        print!("Press Enter to close this window.");
        let _ = std::io::stdout().flush();
        let _ = std::io::stdin().read_line(&mut String::new());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The last-submissions file stays off in both launchers: no line of
    /// the script sets it (a comment may name it), nor does the table.
    #[test]
    fn the_launchers_leave_the_last_file_off() {
        assert!(SETTINGS.iter().chain(CARD8).chain(RAM16_AUTO).chain(RAM16_PROFILE).all(|(k, _)| *k != "VICTORY_LAST_FILE"));
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        assert!(!ps.lines().any(|l| !l.trim_start().starts_with('#') && l.contains("VICTORY_LAST_FILE")));
    }

    /// Ten logs kept, and each removed log's last-submissions file with it;
    /// a last-submissions file is not counted as a log.
    #[test]
    fn old_logs_go_with_their_last_files() {
        let dir = std::env::temp_dir().join(format!("victory-logs-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..12 {
            let log = dir.join(format!("{LOG_PREFIX}20261201-1200{i:02}-1.log"));
            std::fs::write(&log, "").unwrap();
            std::fs::write(last_file_of(&log), "").unwrap();
        }
        let new = log_file(&dir).unwrap();
        let mut left: Vec<String> =
            std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        let _ = std::fs::remove_dir_all(&dir);
        let logs: Vec<&String> = left.iter().filter(|n| n.ends_with(".log")).collect();
        let lasts: Vec<&String> = left.iter().filter(|n| n.ends_with(".last.txt")).collect();
        assert_eq!((logs.len(), lasts.len()), (9, 9), "{left:?}");
        assert!(logs[0].contains("-120003-"), "the oldest three went: {left:?}");
        assert!(lasts[0].contains("-120003-") && lasts[0].ends_with("-1.last.txt"), "{left:?}");
        assert!(new.to_string_lossy().ends_with(".log"));
    }

    fn options() -> Play {
        Play {
            exe: None,
            series_s: false,
            res: "1440".to_owned(),
            dlss: "quality".to_owned(),
            framegen: None,
            framegen_ready: false,
            no_framegen_ready: false,
            fg_type: "auto".to_owned(),
            fps: 1000,
            more: Vec::new(),
            preload: false,
            card_8gb: false,
            no_card_8gb: false,
            ram_16gb: false,
            no_ram_16gb: false,
            ram16: false,
            no_picture_fixes: false,
            low_water_light: false,
        }
    }

    /// `--low-water-light` (-LowWaterLight): VICTORY_WATER_LIGHT=0, unset
    /// without it; the menu and `--set` still go over it, a restart keeps it.
    #[test]
    fn low_water_light_only_when_asked() {
        let dir = Path::new(r"C:\nvidia");
        let (s, _) = settings(&options(), &[], Some(dir), &[]);
        assert!(!s.contains_key("VICTORY_WATER_LIGHT"));
        let mut o = options();
        o.low_water_light = true;
        let (s, _) = settings(&o, &[], Some(dir), &[]);
        assert_eq!(s.get("VICTORY_WATER_LIGHT").map(String::as_str), Some("0"));
        let menu = [("VICTORY_WATER_LIGHT".to_owned(), String::new())];
        let (s, _) = settings(&o, &menu, Some(dir), &[]);
        assert!(!s.contains_key("VICTORY_WATER_LIGHT"), "the menu's ON goes over it");
        assert!(restart_args(&o, Path::new(r"C:\g.exe")).contains(" --low-water-light"));
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            play: Play,
        }
        assert!(Line::try_parse_from(["x", "--low-water-light"]).unwrap().play.low_water_light);
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        assert!(ps.contains("[switch]$LowWaterLight,"));
        assert!(ps.contains("if ($LowWaterLight) { $settings.VICTORY_WATER_LIGHT = '0' }"));
        // Kept over a restart (Format-RestartArgs; carried through for real in the_powershell_launchers_restart_keeps_its_options).
        assert!(ps.contains("if ($Given.LowWaterLight) { $a += '-LowWaterLight' }"));
    }

    /// v1.9: the three picture fixes on by default in both launchers;
    /// `--no-picture-fixes` (-NoPictureFixes) leaves them unset, `--set`
    /// still goes over it, and a restart keeps it.
    #[test]
    fn picture_fixes_on_by_default_and_off_when_asked() {
        let dir = Path::new(r"C:\nvidia");
        let (s, _) = settings(&options(), &[], Some(dir), &[]);
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        for k in PICTURE_FIXES {
            let value = match k {
                "VICTORY_NAN_SCRUB_ONE" => "7684dd778f02c82f,768b3b09838ccf17",
                "VICTORY_NAN_SCRUB_ONE_AS" => "finite",
                _ => "1",
            };
            assert_eq!(s.get(k).map(String::as_str), Some(value), "{k}");
            assert!(ps.lines().any(|line| line.trim() == format!("{k} = '{value}'")), "{k}");
            assert!(ps.lines().any(|line| line.trim() == format!("$settings.{k} = '{value}'")), "{k}");
        }
        let mut o = options();
        o.no_picture_fixes = true;
        let (s, _) = settings(&o, &[], Some(dir), &[]);
        for k in PICTURE_FIXES {
            assert!(!s.contains_key(k), "{k}");
        }
        o.more = vec!["VICTORY_NAN_SCRUB=1".to_owned()];
        let (s, _) = settings(&o, &[], Some(dir), &[]);
        assert_eq!(s.get("VICTORY_NAN_SCRUB").map(String::as_str), Some("1"));
        assert!(!s.contains_key("VICTORY_BVH_MISS"));
        assert!(restart_args(&o, Path::new(r"C:\g.exe")).contains(" --no-picture-fixes "));
        assert!(ps.contains("[switch]$NoPictureFixes,"));
        assert!(ps.contains(
            "if ($NoPictureFixes) { foreach ($k in 'VICTORY_BVH_MISS', 'VICTORY_NAN_SCRUB', 'VICTORY_NAN_SCRUB_ONE', 'VICTORY_NAN_SCRUB_ONE_AS', 'VICTORY_BVH_MISS_SHADE') { $settings.Remove($k) } }"
        ));
    }

    /// The 8 GB profile: below 10,000 MB of the card's own memory or asked,
    /// never with --no-card-8gb; over the defaults, under the menu and --set;
    /// the PowerShell launcher has the same limit and table.
    #[test]
    fn the_8gb_profile_below_10000_mb_or_when_asked() {
        let mut o = options();
        assert!(card8_on(&o, Some(8_188)) && card8_on(&o, Some(9_999)));
        assert!(!card8_on(&o, Some(10_000)) && !card8_on(&o, Some(12_282)) && !card8_on(&o, None));
        o.card_8gb = true;
        assert!(card8_on(&o, Some(24_000)) && card8_on(&o, None));
        o.no_card_8gb = true;
        assert!(!card8_on(&o, Some(8_188)) && !card8_on(&o, None));
        o.card_8gb = false;
        assert!(!card8_on(&o, Some(8_188)));

        // Kept over a restart from the menu (--no-card-8gb over --card-8gb).
        o.card_8gb = true;
        assert!(restart_args(&o, Path::new("g.exe")).ends_with(" --no-card-8gb"));
        o.no_card_8gb = false;
        assert!(restart_args(&o, Path::new("g.exe")).ends_with(" --card-8gb"));

        // The profile's switches go over the defaults; the menu and --set over them. With
        // a table of the test's own (CARD8 itself is empty until measured), and CARD8's
        // own rows where it has some.
        let dir = Some(Path::new("x"));
        let table: &[(&str, &str)] = &[("VICTORY_SLOT_EVICT", "1"), ("VICTORY_CARD8_TEST", "a"), ("VICTORY_CARD8_SET", "b")];
        let (plain, _) = settings(&options(), &[], dir, &[]);
        let (s, _) = settings(&options(), &[], dir, table);
        for &(k, v) in table {
            assert_eq!(s.get(k).map(String::as_str), Some(v), "{k}");
        }
        let mut o = options();
        o.more = vec!["VICTORY_CARD8_SET=mine".to_owned()];
        let (s, _) = settings(&o, &parse_menu("VICTORY_CARD8_TEST=saved\r\nVICTORY_SLOT_EVICT=\r\n"), dir, table);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_CARD8_TEST"), get("VICTORY_CARD8_SET"), get("VICTORY_SLOT_EVICT")), (Some("saved"), Some("mine"), None));
        let (s, _) = settings(&options(), &[], dir, CARD8);
        let mut want = plain.clone();
        for &(k, v) in CARD8 {
            want.insert(k.to_owned(), v.to_owned());
        }
        assert_eq!(s, want);

        // The card named by --set (the last; empty: none named), else by the menu (empty: the
        // window's own).
        let menu = parse_menu("VICTORY_ADAPTER=AMD\r\n");
        assert_eq!(named_adapter(&options(), &menu).as_deref(), Some("AMD"));
        assert_eq!(named_adapter(&options(), &parse_menu("VICTORY_ADAPTER=\r\n")), None);
        // A file saved with a byte-order mark: its first line read as any other.
        assert_eq!(parse_menu("\u{FEFF}VICTORY_ADAPTER=AMD\r\nVICTORY_X=1\r\n"), parse_menu("VICTORY_ADAPTER=AMD\r\nVICTORY_X=1\r\n"));
        assert_eq!(parse_menu("\u{FEFF}VICTORY_ADAPTER=AMD\r\n").len(), 1);
        assert_eq!(named_adapter(&options(), &[]), None);
        let mut o = options();
        o.more = vec!["VICTORY_ADAPTER = RTX".to_owned(), "VICTORY_X=1".to_owned()];
        assert_eq!(named_adapter(&o, &menu).as_deref(), Some("RTX"));
        o.more.push("VICTORY_ADAPTER=".to_owned());
        assert_eq!(named_adapter(&o, &menu).as_deref(), Some(""));

        // The PowerShell launcher: the same limit and the same table.
        // The window's line, the same words as the PowerShell launcher's check.
        let mut o = options();
        assert_eq!(
            card8_line(&o, Some(8_188), true).as_deref(),
            Some("The card has 8188 MB of its own memory, under 10 GB: the game's budget on it is about 7164 MB, less what other programs hold. Expect textures to sharpen later and short stutters in busy scenes; close other programs that use the card, and DLSS Performance or the Series S profile (F1 menu) leave more room. The 8 GB profile is on (--no-card-8gb turns it off); no switches in it yet.")
        );
        assert_eq!(card8_line(&o, Some(12_282), true), None);
        assert_eq!(card8_line(&o, None, false), None);
        o.card_8gb = true;
        assert_eq!(card8_line(&o, Some(12_282), false).as_deref(), Some("The 8 GB profile is on (asked with --card-8gb)."));
        o.no_card_8gb = true;
        assert_eq!(card8_line(&o, None, true), None);
        assert_eq!(
            card8_line(&o, Some(8_188), true).as_deref(),
            Some("The card has 8188 MB of its own memory, under 10 GB: the game's budget on it is about 7164 MB, less what other programs hold. Expect textures to sharpen later and short stutters in busy scenes; close other programs that use the card, and DLSS Performance or the Series S profile (F1 menu) leave more room. The 8 GB profile is off (--no-card-8gb).")
        );
        let checks = include_str!("../../../scripts/launch-checks.ps1");
        assert!(checks.contains(&format!("$card8BelowMB = {CARD8_BELOW_MB}")));
        assert!(checks.contains("\"The card has $CardMB MB of its own memory, under 10 GB: the game's budget on it is about $([int64][math]::Floor($CardMB * 7 / 8)) MB, less what other programs hold. Expect textures to sharpen later and short stutters in busy scenes; close other programs that use the card, and DLSS Performance or the Series S profile (F1 menu) leave more room. The 8 GB profile is $("));
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        assert!(ps.contains("\"The 8 GB profile is on $card8How.\""));
        let table = ps.split("$card8 = [ordered]@{").nth(1).and_then(|t| t.split('}').next()).expect("$card8 table");
        let rows: Vec<&str> = table.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
        let want: Vec<String> = CARD8.iter().map(|(k, v)| format!("{k} = '{v}'")).collect();
        assert_eq!(rows, want);
    }

    #[test]
    fn a_restart_keeps_the_options_of_the_command_line() {
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            play: Play,
        }
        let exe = Path::new(r"C:\Games\GTA VI's\game_scarlett_master.exe");
        let first = [
            "x", "--series-s", "--dlss", "performance", "--framegen", "2", "--fg-type", "dlss", "--set", "VICTORY_MFG_UNLOCKER=1", "--set",
            "VICTORY_X=a b", "--preload",
        ];
        let o = Line::try_parse_from(first).unwrap().play;
        let args = restart_args(&o, exe);
        assert_eq!(
            args,
            r"play 'C:\Games\GTA VI''s\game_scarlett_master.exe' --series-s --res '1440' --dlss 'performance' --framegen 2 --fg-type 'dlss' --fps 1000 --set 'VICTORY_MFG_UNLOCKER=1' --set 'VICTORY_X=a b'"
        );
        // Read back as PowerShell reads it: the same options again, and no preload.
        let mut words: Vec<String> = Vec::new();
        let (mut word, mut open, mut chars) = (String::new(), false, args.chars().peekable());
        while let Some(c) = chars.next() {
            match c {
                '\'' if open && chars.peek() == Some(&'\'') => {
                    word.push('\'');
                    chars.next();
                }
                '\'' => open = !open,
                ' ' if !open => words.push(std::mem::take(&mut word)),
                _ => word.push(c),
            }
        }
        words.push(word);
        assert_eq!(words[1], exe.to_string_lossy());
        let again = Line::try_parse_from(std::iter::once("x".to_owned()).chain(words.into_iter().skip(2))).unwrap().play;
        assert_eq!(restart_args(&again, exe), args);
        assert!(o.preload && !again.preload);
        let plain = Line::try_parse_from(["x"]).unwrap().play;
        assert_eq!(
            restart_args(&plain, exe),
            r"play 'C:\Games\GTA VI''s\game_scarlett_master.exe' --res '1440' --dlss 'quality' --fg-type 'auto' --fps 1000"
        );
    }

    /// The PowerShell launcher's restart (F1's SAVE AND RESTART): what it puts in
    /// VICTORY_MENU_ARGS, run through the command line the menu starts
    /// (crates\victory-gpu\src\host\menu.rs, `restart`), arrives in the launcher's
    /// own parameters as this start had them. It once carried only -Exe, -Build
    /// and a few switches, and the launcher clears the inherited switches, so a
    /// restart came back without -FrameGen, -Dlss, -SeriesS and -More.
    /// play-foxhound.ps1's functions (Format-RestartArgs, Join-Settings).
    fn foxhound_functions() -> &'static str {
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        let start = ps.find("function Format-RestartArgs").expect("Format-RestartArgs");
        let end = ps.find("# End of Format-RestartArgs.").expect("its end");
        &ps[start..end]
    }

    /// `command` run by Windows PowerShell as the F1 menu's restart runs it (`"` as `\"`); its output.
    fn powershell(command: &str) -> String {
        use std::os::windows::process::CommandExt;
        let out = std::process::Command::new("powershell.exe")
            .raw_arg("-NoProfile -NonInteractive -ExecutionPolicy Bypass -Command")
            .raw_arg(format!("\"{}\"", command.replace('"', "\\\"")))
            .output()
            .expect("powershell.exe");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    }

    #[test]
    fn the_powershell_launcher_sets_read_bounce_only_before_windows_11() {
        let got = powershell(&format!(
            "{}\r\nforeach ($build in 19045, 21999, 22000, 26100) {{ \
             $s = @{{}}; Set-WindowsReadDefaults $s $build; \
             if ($s.ContainsKey('VICTORY_READ_BOUNCE')) {{ $s.VICTORY_READ_BOUNCE }} else {{ 'unset' }} }}",
            foxhound_functions()
        ));
        assert_eq!(got.lines().collect::<Vec<_>>(), ["1", "1", "unset", "unset"]);
    }

    /// The PowerShell launcher's switches: the options, -More over them, the F1
    /// menu's file over both (an empty value unsets). -More comes back at every
    /// restart from the menu, so a switch in both (VICTORY_LEAVE_OUT, a menu item
    /// PLAY_FRAMEGEN's -FaceMeshFix puts in -More) must not undo the menu.
    #[test]
    fn the_powershell_launchers_menu_wins_over_more() {
        let got = powershell(&format!(
            "{}\r\n$s = @{{ A = 'option'; B = 'option'; C = 'option'; E = 'option' }}\r\n\
             $menu = [ordered]@{{ A = 'menu'; B = ''; VICTORY_MENU_DLSS = 'balanced' }}\r\n\
             Join-Settings $s $menu @{{ A = 'more'; B = 'more'; D = 'more'; E = 'more' }}\r\n\
             ($s.Keys | Sort-Object | ForEach-Object {{ \"$_=$($s[$_])\" }}) -join ' '",
            foxhound_functions()
        ));
        assert_eq!(got, "A=menu C=option D=more E=more");
    }

    #[test]
    fn shader_model_probe_inherits_or_overrides_the_adapter_even_when_card8_is_disabled() {
        let mut o = options();
        o.no_card_8gb = true;
        let adapter = |o: &Play, menu| {
            let named = named_adapter(o, &parse_menu(menu));
            let command = shader_model_command(Path::new("victory"), named.as_deref());
            command.get_envs().find(|(k, _)| *k == "VICTORY_ADAPTER")
                .and_then(|(_, v)| v).map(|v| v.to_string_lossy().into_owned())
        };
        assert_eq!(adapter(&o, ""), None);
        assert_eq!(adapter(&o, "VICTORY_ADAPTER=RTX"), Some("RTX".into()));
        o.more.push("VICTORY_ADAPTER=Intel".into());
        assert_eq!(adapter(&o, "VICTORY_ADAPTER=RTX"), Some("Intel".into()));
        o.more.push("VICTORY_ADAPTER=".into());
        assert_eq!(adapter(&o, "VICTORY_ADAPTER=RTX"), Some(String::new()));
    }

    #[test]
    fn small_ram_windows_include_the_boundary_and_exclude_unknown_ram() {
        let checks = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/launch-checks.ps1");
        let path = checks.to_string_lossy().replace('\'', "''");
        let got = powershell(&format!(". '{path}'; (0, 16, 16.5, 16.51, 32 | ForEach-Object {{ Test-SmallRamWindows $_ }}) -join ','"));
        assert_eq!(got, "False,True,True,False,False");
    }

    #[test]
    fn the_powershell_launchers_restart_keeps_its_options() {
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        let function = foxhound_functions();
        let params = ps.find("param(").expect("param block");
        let params = &ps[params..params + ps[params..].find("\n)").expect("param block's end")];
        let made = |given: &str, more: &str| powershell(&format!("{function}\r\nFormat-RestartArgs @{{{given}}} @{{{more}}}"));
        // The launcher's own parameters, saying what they were given.
        let dir = std::env::temp_dir().join(format!("victory-restart-args-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let probe = dir.join("launcher's probe.ps1");
        let body = format!(
            "{params}\r\n)\r\n\"$Exe|$Build|$SeriesS|$Res|$Dlss|$FrameGen|$FrameGenX|$FrameGenReady|$FgType|$Fps|$FixedStep|$PictureFixes|$NoPictureFixes|$LowWaterLight|$Card8GB|$NoCard8GB|\" + \
             (($More.Keys | Sort-Object | ForEach-Object {{ \"$_=$($More[$_])\" }}) -join ';')\r\n"
        );
        std::fs::write(&probe, [b"\xEF\xBB\xBF".as_slice(), body.as_bytes()].concat()).unwrap();
        // As menu.rs's `restart` writes it (no preload).
        let restarted = |args: &str| {
            let play = probe.to_string_lossy().replace('\'', "''");
            powershell(&format!("& '{play}' {args}"))
        };
        let full = made(
            r"Exe='C:\Games\GTA VI''s\game_scarlett_master.exe'; Build='release'; SeriesS=$true; Res='1080to1440'; Dlss='performance'; FrameGen=$true; FrameGenX=4; FrameGenReady=$false; NoFrameGenReady=$false; FgType='dlss'; Fps=60; FixedStep=$false; PictureFixes=$true; NoPictureFixes=$false; LowWaterLight=$true; Card8GB=$true; NoCard8GB=$false",
            r"VICTORY_THIN_THREADS='12'; VICTORY_PLACED_ORDER='1'; VICTORY_X='it''s a b; c'",
        );
        let plain = made(
            r"Exe='C:\g.exe'; Build='diag'; Res='1440'; Dlss='quality'; FrameGenX=2; FrameGenReady=$true; NoFrameGenReady=$false; FgType='auto'; Fps=1000; FixedStep=$true; PictureFixes=$true; NoPictureFixes=$true; NoCard8GB=$true; Card8GB=$true; NoSmallRamWindows=$true",
            "",
        );
        let got = (restarted(&full), restarted(&plain));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            got.0,
            r"C:\Games\GTA VI's\game_scarlett_master.exe|release|True|1080to1440|performance|True|4|False|dlss|60|False|True|False|True|True|False|VICTORY_PLACED_ORDER=1;VICTORY_THIN_THREADS=12;VICTORY_X=it's a b; c",
            "{full}"
        );
        assert_eq!(got.1, r"C:\g.exe|diag|False|1440|quality|False|2|True|auto|1000|True|False|True|False|False|True|", "{plain}");
        assert!(plain.contains("-NoSmallRamWindows"));
        assert!(!plain.contains("-More"));
    }

    #[test]
    fn the_verbatim_prefix_goes_and_a_share_keeps_its_server() {
        let plain = |p: &str| without_verbatim_prefix(Path::new(p));
        assert_eq!(
            plain(r"\\?\C:\Games\GTA6\game_scarlett_master.exe"),
            Path::new(r"C:\Games\GTA6\game_scarlett_master.exe")
        );
        // What `canonicalize` gives a title on a network share or mapped drive: still a share.
        assert_eq!(
            plain(r"\\?\UNC\nas\games\GTA6\game_scarlett_master.exe"),
            Path::new(r"\\nas\games\GTA6\game_scarlett_master.exe")
        );
        assert_eq!(
            plain(r"D:\dump\game_scarlett_master.exe"),
            Path::new(r"D:\dump\game_scarlett_master.exe")
        );
    }

    #[test]
    fn a_plain_start_is_the_launchers() {
        let dir = Path::new(r"C:\nvidia");
        let (s, series_s) = settings(&options(), &[], Some(dir), &[]);
        assert!(!series_s);
        for (k, v) in SETTINGS {
            assert_eq!(s.get(*k).map(String::as_str), Some(*v), "{k}");
        }
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!(get("VICTORY_TEXTURE_CATCHUP"), Some("0"));
        assert_eq!(get("VICTORY_TEXTURE_STAGE_MS"), Some("32"));
        assert_eq!(get("VICTORY_PIPELINE_LOWEST"), Some("0"));
        assert_eq!(get("VICTORY_PIPELINE_WORKERS"), Some("12"));
        assert_eq!(get("VICTORY_PIPELINE_SLOW"), Some("0"));
        for key in ["VICTORY_TEXSPK_PASS_MS", "VICTORY_PASSES_HOT", "VICTORY_HELPER_PRIORITY"] {
            assert!(!s.contains_key(key), "{key}");
        }
        assert_eq!((get("VICTORY_BVH_MISS"), get("VICTORY_NAN_SCRUB")), (Some("1"), Some("1")));
        assert_eq!(get("VICTORY_BVH_MISS_SHADE"), Some("1"));
        // v1.9: DirectStorage's four workers at normal priority. v1.9.1: textures kept unchecked again (unset).
        assert_eq!(get("VICTORY_KEEP_SHOWN"), None);
        assert_eq!((get("VICTORY_DSTORAGE_WORKERS"), get("VICTORY_DSTORAGE_PRIORITY")), (Some("4"), Some("0")));
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        for row in ["VICTORY_DSTORAGE_WORKERS = '4'", "VICTORY_DSTORAGE_PRIORITY = '0'"] {
            assert!(ps.lines().any(|l| l.trim() == row), "{row}");
        }
        assert!(!ps.lines().any(|l| l.trim().starts_with("VICTORY_KEEP_SHOWN =")), "KEEP_SHOWN set in the .ps1");
        assert_eq!((get("VICTORY_ALIAS_DIRECT"), get("VICTORY_WINDOWS_BAR_MB")), (Some("1"), Some("0")));
        assert_eq!(get("VICTORY_EARLY_SAVE_S"), Some("60"));
        assert_eq!((get("VICTORY_SUBMIT_SPLIT"), get("VICTORY_GUARDS_SHARD")), (Some("1"), Some("1")));
        assert_eq!(get("VICTORY_HASH_ONCE"), Some("1"));
        assert_eq!(get("VICTORY_SLOTS_TOGETHER"), Some("1"));
        // v1.9: the rescue is off in the launchers too (not set).
        assert_eq!(get("VICTORY_FG_RESCUE"), None);
        assert_eq!(get("VICTORY_FG_RESCUE_AT"), None);
        // v1.8.3: one frame token per frame, on in the launchers only.
        assert_eq!(get("VICTORY_SL_ONE_TOKEN"), None);
        // v1.9.4: the token ahead (A) off again by the owner's eye; B, T and the gap test unset too.
        assert_eq!(get("VICTORY_SL_TOKEN_AHEAD"), None);
        assert_eq!((get("VICTORY_SL_DLSS_STEER"), get("VICTORY_SL_SIM_AT_PRESENT")), (None, None));
        assert_eq!(get("VICTORY_SL_GAP_START"), None);
        assert_eq!((get("VICTORY_ASK_FIRST"), get("VICTORY_ASK_AHEAD")), (Some("1"), None));
        // v1.8.1: the read-only skip is off (unset), and its check too.
        assert_eq!((get("VICTORY_GPU_RO_SKIP"), get("VICTORY_GPU_RO_CHECK")), (None, None));
        assert_eq!((get("VICTORY_WRITE_MARKS"), get("VICTORY_MARKS_HONOUR")), (Some("1"), Some("1")));
        assert_eq!((get("VICTORY_LAND_TITLE_WINS"), get("VICTORY_LAND_CLASH")), (Some("0"), None));
        // v1.8.3: read-only memory out of the planner's read test for fills.
        assert_eq!(get("VICTORY_GPU_RO_PLAN"), Some("1"));
        // The last-submissions file is the test squad's to turn on, never the launchers'.
        assert_eq!(get("VICTORY_LAST_FILE"), None);
        // v1.8.2: the world-entry freeze's two switches.
        assert_eq!((get("VICTORY_WAIT_RESIDENT_UPLOADS"), get("VICTORY_SEND_CHUNKS")), (Some("0"), Some("1")));
        // v1.9: indirect ranges inside their buffers (with the window it bounds).
        assert_eq!((get("VICTORY_INDIRECT_RANGE"), get("VICTORY_INDIRECT_WINDOW")), (Some("1"), Some("1")));
        // v1.9.1: the pipeline wait once, at most 33 ms a frame.
        assert_eq!((get("VICTORY_PIPELINE_WAIT_ONCE"), get("VICTORY_PIPELINE_WAIT_MS")), (Some("1"), Some("33")));
        // v1.9.2: the tree culling on.
        assert_eq!(get("VICTORY_TREE_CULL"), Some("1"));
        // v1.9.7: the LDS analysis' further proofs on, in both launchers.
        assert_eq!(get("VICTORY_FILE_BUFFERED"), Some("1"));
        assert!(ps.lines().any(|l| l.trim() == "VICTORY_FILE_BUFFERED = '1'"));
        assert_eq!(get("VICTORY_LDS_PROOFS"), Some("1"));
        assert!(ps.lines().any(|l| l.trim() == "VICTORY_LDS_PROOFS = '1'"));
        assert_eq!(get("VICTORY_WATCH_SKIP_REFUSED"), Some("1"));
        assert!(ps.lines().any(|l| l.trim() == "VICTORY_WATCH_SKIP_REFUSED = '1'"));
        assert_eq!(get("VICTORY_VT_WRITE_WAIT"), Some("1"));
        assert_eq!(get("VICTORY_REMAP_WAIT_TOUCHING"), Some("count"));
        assert_eq!(get("VICTORY_LONG_FRAME_LINES"), Some("1"));
        assert!(ps.lines().any(|l| l.trim() == "VICTORY_REMAP_WAIT_TOUCHING = 'count'"));
        assert!(ps.lines().any(|l| l.trim() == "VICTORY_LONG_FRAME_LINES = '1'"));
        assert!(ps.lines().any(|l| l.trim() == "VICTORY_VT_WRITE_WAIT = '1'"));
        // v1.9.7: the in-scattering pass under water only, in both launchers.
        assert_eq!(get("VICTORY_SCATTER_UNDER_WATER"), Some("1"));
        assert!(ps.lines().any(|l| l.trim() == "VICTORY_SCATTER_UNDER_WATER = '1'"));
        // v1.9.4: the focus state from the system's foreground, and the hand-over at the start, in both launchers.
        assert_eq!((get("VICTORY_FOCUS_REAL"), get("VICTORY_FRONT_AT_START")), (Some("1"), Some("1")));
        for row in ["VICTORY_FOCUS_REAL = '1'", "VICTORY_FRONT_AT_START = '1'"] {
            assert!(ps.lines().any(|l| l.trim() == row), "{row}");
        }
        // A preload builds only the drawn-with pipelines; the automatic one stays off.
        assert_eq!((get("VICTORY_PRELOAD_USED"), get("VICTORY_PRELOAD_AUTO")), (Some("1"), None));
        assert_eq!((get("VICTORY_POOL_SMALL"), get("VICTORY_POOL_SMALL_APART")), (Some("1"), Some("1")));
        assert_eq!(get("VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB"), Some("512"));
        // v1.7.3: the host's spares at the exe's defaults (as in v1.4).
        for key in ["VICTORY_BUFFERS_AHEAD", "VICTORY_EXACT_POOL_MB", "VICTORY_SEND_SPARE_MB"] {
            assert!(!s.contains_key(key), "{key}");
        }
        assert_eq!(get("VICTORY_NATIVE_1440P"), Some("1"));
        assert_eq!((get("VICTORY_DLSS"), get("VICTORY_DLSS_MODE")), (Some("1"), Some("quality")));
        assert_eq!(get("VICTORY_STREAMLINE_DIR"), Some(r"C:\nvidia"));
        // frame generation off and not made ready: no swap chain of Streamline's, no memory held back
        assert!(!s.contains_key("VICTORY_FRAMEGEN") && !s.contains_key("VICTORY_FRAMEGEN_X"));
        assert!(!s.contains_key("VICTORY_FSR_FRAMEGEN") && !s.contains_key("VICTORY_TEXTURE_ROOM_PERCENT"));
        assert_eq!(get("VICTORY_DYNAMIC_SLOTS"), Some("393216"));
        assert_eq!(get("VICTORY_SLOT_EVICT"), Some("0"));
        assert_eq!(get("VICTORY_HOST_TEXTURE_SWEEP"), Some("0"));
        // ready, off, with a little memory held back for it, when asked
        let mut o = options();
        o.framegen_ready = true;
        let (s, _) = settings(&o, &[], Some(dir), &[]);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_FRAMEGEN"), get("VICTORY_FRAMEGEN_X")), (Some("1"), Some("0")));
        assert_eq!(get("VICTORY_TEXTURE_ROOM_PERCENT"), Some("86"));
        assert_eq!(get("VICTORY_FRAMEGEN_ROOM_RESERVE"), Some("1"));
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("1000"));
        assert_eq!((get("VICTORY_MENU_DLSS"), get("VICTORY_MENU_FRAMEGEN")), (Some("quality"), Some("0")));
        assert_eq!((get("VICTORY_MENU_CONSOLE"), get("VICTORY_MENU_FPS")), (Some("series-x"), Some("1000")));
        o.framegen = Some(2);
        let (s, _) = settings(&o, &[], Some(dir), &[]);
        assert_eq!(s.get("VICTORY_TEXTURE_ROOM_PERCENT").map(String::as_str), Some("90"));
        assert_eq!(s.get("VICTORY_FRAMEGEN_ROOM_RESERVE").map(String::as_str), Some("1"));
        o.more = vec!["VICTORY_TEXTURE_ROOM_PERCENT=92".to_owned()];
        let (s, _) = settings(&o, &[], Some(dir), &[]);
        assert_eq!(s.get("VICTORY_TEXTURE_ROOM_PERCENT").map(String::as_str), Some("92"));
        assert!(!s.contains_key("VICTORY_FRAMEGEN_ROOM_RESERVE"));
    }

    #[test]
    fn without_nvidias_files_there_is_no_dlss() {
        let (s, _) = settings(&options(), &[], None, &[]);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert!(!s.contains_key("VICTORY_DLSS") && !s.contains_key("VICTORY_FRAMEGEN"));
        assert_eq!(get("VICTORY_MENU_DLSS"), Some("off"));
        // nor FSR 3 frame generation, off and not made ready
        assert!(!s.contains_key("VICTORY_FSR_FRAMEGEN") && !s.contains_key("VICTORY_FRAMEGEN_X"));
        assert!(!s.contains_key("VICTORY_TEXTURE_ROOM_PERCENT"));
        assert_eq!(get("VICTORY_MENU_FG_TYPE"), Some("auto"));
        // nor when asked: made ready without DLSS, the title's own FidelityFX check stopped the
        // game (#331, #459)
        let mut o = options();
        o.framegen_ready = true;
        let (s, _) = settings(&o, &[], None, &[]);
        assert!(!s.contains_key("VICTORY_FSR_FRAMEGEN") && !s.contains_key("VICTORY_FRAMEGEN_X"));
    }

    #[test]
    fn fsr_chosen_leaves_dlss_frame_generation_unasked() {
        let mut o = options();
        o.framegen = Some(3);
        let menu = parse_menu("VICTORY_MENU_FG_TYPE=fsr\r\n");
        let (s, _) = settings(&o, &menu, Some(Path::new("x")), &[]);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_DLSS"), get("VICTORY_FRAMEGEN")), (Some("1"), None));
        // FSR: 2X MAX (capped from 3x, and keeps the 2x 90% texture budget rather than DLSS 3x+'s 74%)
        assert_eq!((get("VICTORY_FSR_FRAMEGEN"), get("VICTORY_FRAMEGEN_X")), (Some("1"), Some("2")));
        assert_eq!((get("VICTORY_MENU_FG_TYPE"), get("VICTORY_MENU_FRAMEGEN")), (Some("fsr"), Some("2")));
        assert_eq!(get("VICTORY_TEXTURE_ROOM_PERCENT"), Some("90"));
        // Saved 6x in victory-settings.txt with fsr is also capped at 2x
        let menu6 = parse_menu("VICTORY_MENU_FG_TYPE=fsr\r\nVICTORY_MENU_FRAMEGEN=6\r\n");
        let (s6, _) = settings(&o, &menu6, Some(Path::new("x")), &[]);
        assert_eq!((s6.get("VICTORY_FRAMEGEN_X").map(String::as_str), s6.get("VICTORY_MENU_FRAMEGEN").map(String::as_str)), (Some("2"), Some("2")));
        assert_eq!(s6.get("VICTORY_TEXTURE_ROOM_PERCENT").map(String::as_str), Some("90"));
        // dlss: no FSR 3, keeps 3x and 74% texture room
        o.fg_type = "dlss".to_owned();
        let (s, _) = settings(&o, &[], Some(Path::new("x")), &[]);
        assert_eq!((s.get("VICTORY_FRAMEGEN").map(String::as_str), s.get("VICTORY_FSR_FRAMEGEN")), (Some("1"), None));
        assert_eq!(s.get("VICTORY_VFG_X"), None);
        assert_eq!((s.get("VICTORY_FRAMEGEN_X").map(String::as_str), s.get("VICTORY_TEXTURE_ROOM_PERCENT").map(String::as_str)), (Some("3"), Some("74")));
    }

    #[test]
    fn vfg_chosen_is_optional_and_leaves_streamline_and_fsr_fg_off() {
        // With DLSS upscaling present: VFG sets VICTORY_VFG_X, keeps VICTORY_DLSS=1,
        // and leaves Streamline FG and FSR 3 FG unasked.
        let mut o = options();
        o.framegen = Some(4);
        let menu = parse_menu("VICTORY_MENU_FG_TYPE=vfg\r\nVICTORY_VFG_QUALITY=2\r\n");
        let (s, series_s) = settings(&o, &menu, Some(Path::new("x")), &[]);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert!(!series_s);
        assert_eq!(get("VICTORY_DLSS"), Some("1"));
        assert_eq!(get("VICTORY_VFG_X"), Some("4"));
        assert_eq!(get("VICTORY_VFG_QUALITY"), Some("2"));
        assert_eq!(get("VICTORY_MENU_FG_TYPE"), Some("vfg"));
        assert_eq!(get("VICTORY_MENU_FRAMEGEN"), Some("4"));
        assert_eq!(get("VICTORY_FRAMEGEN"), None);
        assert_eq!(get("VICTORY_FRAMEGEN_X"), None);
        assert_eq!(get("VICTORY_FSR_FRAMEGEN"), None);

        // Without DLSS: VFG falls back to Series S and drops patched 1440p/1080p flags.
        let (s, series_s) = settings(&o, &menu, None, &[]);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert!(series_s);
        assert_eq!(get("VICTORY_VFG_X"), Some("4"));
        assert_eq!(get("VICTORY_NATIVE_1440P"), None);
        assert_eq!(get("VICTORY_RENDER_1080P"), None);
        assert_eq!(get("VICTORY_MENU_CONSOLE"), Some("series-s"));

        // Default auto: VFG stays completely off.
        let (s, _) = settings(&o, &[], Some(Path::new("x")), &[]);
        assert_eq!(s.get("VICTORY_VFG_X"), None);
        assert_eq!(s.get("VICTORY_FRAMEGEN").map(String::as_str), Some("1"));

        // Explicit VFG with no quality saved defaults to Medium (1).
        let menu_no_q = parse_menu("VICTORY_MENU_FG_TYPE=vfg\r\n");
        let (s, _) = settings(&o, &menu_no_q, Some(Path::new("x")), &[]);
        assert_eq!(s.get("VICTORY_VFG_QUALITY").map(String::as_str), Some("1"));
    }

    #[test]
    fn rtx30_dlssg_auto_fg_type_keeps_dlssg_probe_and_fsr_fallback_even_with_vfg_files() {
        let mut o = options();
        o.framegen = Some(2);

        // RTX 20 / 30 (even WITH VFG files present): auto MUST NOT hijack to VFG;
        // it keeps VICTORY_FRAMEGEN=1 (so modified nvidia-sdk DLLs or MFG Unlocker work)
        // AND VICTORY_FSR_FRAMEGEN=1 (so stock DLLs fall back to native AMD FSR 3).
        for card in [
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 2080 Ti",
            "NVIDIA GeForce RTX 3060",
            "NVIDIA GeForce RTX 3080 Ti",
            "NVIDIA Quadro RTX 4000",
            "NVIDIA RTX A4000",
            "NVIDIA TITAN RTX",
        ] {
            for has_vfg in [true, false] {
                let (s, _) = settings_for(&o, &[], Some(Path::new("x")), &[], Some(card), has_vfg);
                let get = |k: &str| s.get(k).map(String::as_str);
                assert_eq!(get("VICTORY_VFG_X"), None, "card {card} has_vfg={has_vfg}");
                assert_eq!(get("VICTORY_MENU_FG_TYPE"), Some("auto"), "card {card}");
                assert_eq!(get("VICTORY_DLSS"), Some("1"), "card {card}");
                assert_eq!(get("VICTORY_FRAMEGEN"), Some("1"), "card {card} has_vfg={has_vfg}");
                assert_eq!(get("VICTORY_FSR_FRAMEGEN"), Some("1"), "card {card} has_vfg={has_vfg}");
                assert_eq!(get("VICTORY_FRAMEGEN_X"), Some("2"), "card {card} has_vfg={has_vfg}");
            }
        }

        // RTX 40 / 50 (even WITH VFG files installed): auto stays DLSS Frame Generation.
        for card in [
            "NVIDIA GeForce RTX 4070",
            "NVIDIA GeForce RTX 5070 Ti",
            "NVIDIA RTX 2000 Ada Generation",
            "NVIDIA RTX PRO 4000 Blackwell SFF Edition",
        ] {
            let (s, _) = settings_for(&o, &[], Some(Path::new("x")), &[], Some(card), true);
            let get = |k: &str| s.get(k).map(String::as_str);
            assert_eq!(get("VICTORY_VFG_X"), None, "rtx40/50 {card}");
            assert_eq!(get("VICTORY_FRAMEGEN"), Some("1"), "rtx40/50 {card}");
            assert_eq!(get("VICTORY_FRAMEGEN_X"), Some("2"), "rtx40/50 {card}");
        }

        // Non-NVIDIA / GTX (even WITH VFG files installed): unchanged.
        for card in [
            "NVIDIA GeForce GTX 1080 Ti",
            "NVIDIA GeForce GTX 1660 SUPER",
            "AMD Radeon RX 7900 XTX",
            "Intel(R) Arc(TM) A770 Graphics",
        ] {
            let (s, _) = settings_for(&o, &[], Some(Path::new("x")), &[], Some(card), true);
            assert_eq!(s.get("VICTORY_VFG_X"), None, "non-rtx {card}");
            assert_eq!(s.get("VICTORY_FSR_FRAMEGEN").map(String::as_str), Some("1"), "non-rtx {card}");
        }
    }

    #[test]
    fn rtx30_dlssg_explicit_dlss_clears_stale_vfg_and_omits_fsr() {
        let mut o = options();
        o.framegen = Some(2);
        let menu = parse_menu("VICTORY_MENU_FG_TYPE=dlss\r\nVICTORY_VFG_X=2\r\n");
        let (s, _) = settings_for(&o, &menu, Some(Path::new("x")), &[], Some("NVIDIA GeForce RTX 3080"), true);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!(get("VICTORY_FRAMEGEN"), Some("1"));
        assert_eq!(get("VICTORY_FRAMEGEN_X"), Some("2"));
        assert_eq!(get("VICTORY_FSR_FRAMEGEN"), None);
        assert_eq!(get("VICTORY_VFG_X"), None);
        assert_eq!(get("VICTORY_MENU_FG_TYPE"), Some("dlss"));
    }

    #[test]
    fn rtx30_dlssg_streamline_dir_prefers_explicit_and_local_over_appdata() {
        let base = std::env::temp_dir().join(format!("victory-sl-dir-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let repo_root = base.join("zip");
        let exe_dir = repo_root.join("target").join("release");
        let repo_sl = repo_root.join("nvidia-sdk").join("Streamline").join("bin").join("x64");
        let local_sl = exe_dir.join("nvidia-sdk").join("Streamline").join("bin").join("x64");
        let appdata_nvidia = base.join("appdata").join("nvidia-sdk");
        let appdata_sl = appdata_nvidia.join("Streamline").join("bin").join("x64");
        let custom_sl = base.join("custom-modded-sdk");
        for d in [&exe_dir, &repo_sl, &local_sl, &appdata_sl, &custom_sl] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(appdata_sl.join("sl.interposer.dll"), b"").unwrap();
        // Only appdata has it -> picks appdata.
        assert_eq!(streamline_dir_from(None, &exe_dir, Some(appdata_nvidia.clone())), Some(appdata_sl.clone()));
        // Repo/zip root nvidia-sdk wins over appdata (matching PLAY_FRAMEGEN.cmd).
        std::fs::write(repo_sl.join("sl.interposer.dll"), b"").unwrap();
        assert_eq!(streamline_dir_from(None, &exe_dir, Some(appdata_nvidia.clone())), Some(repo_sl.clone()));
        // Local beside exe wins over repo root and appdata.
        std::fs::write(local_sl.join("sl.interposer.dll"), b"").unwrap();
        assert_eq!(streamline_dir_from(None, &exe_dir, Some(appdata_nvidia.clone())), Some(local_sl.clone()));
        // Explicit named VICTORY_STREAMLINE_DIR wins over everything.
        std::fs::write(custom_sl.join("sl.interposer.dll"), b"").unwrap();
        assert_eq!(
            streamline_dir_from(Some(custom_sl.clone()), &exe_dir, Some(appdata_nvidia.clone())),
            Some(custom_sl.clone())
        );
        // Saved VICTORY_STREAMLINE_DIR in victory-settings.txt is picked up by named_streamline_dir.
        let menu = parse_menu(&format!("VICTORY_STREAMLINE_DIR={}\r\n", custom_sl.display()));
        assert_eq!(named_streamline_dir(&options(), &menu), Some(custom_sl.clone()));
        // MFG Unlocker loader resolves VICTORY_MFG_UNLOCKER=1 fallback from home when already installed.
        let mfg_home_dir = base.join("home");
        let mfg_dll = mfg_home_dir.join("mfg-unlocker").join(MFG_DLL);
        std::fs::create_dir_all(mfg_dll.parent().unwrap()).unwrap();
        std::fs::write(&mfg_dll, b"").unwrap();
        assert_eq!(resolve_mfg_dll_for_load(None, None, Some(mfg_home_dir.clone())), None);
        assert_eq!(resolve_mfg_dll_for_load(None, Some("0"), Some(mfg_home_dir.clone())), None);
        assert_eq!(resolve_mfg_dll_for_load(None, Some("1"), Some(mfg_home_dir.clone())), Some(mfg_dll.clone()));
        let explicit_dll = base.join("explicit.dll");
        assert_eq!(
            resolve_mfg_dll_for_load(Some(explicit_dll.clone()), None, Some(mfg_home_dir)),
            Some(explicit_dll)
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn what_the_menu_saved_goes_over_the_options() {
        let menu = parse_menu(
            "# Saved by the F1 menu\r\nVICTORY_MENU_FRAMEGEN=6\r\nVICTORY_MENU_CONSOLE=series-s\r\n\
             VICTORY_MENU_DLSS=performance\r\nVICTORY_MENU_FPS=60\r\nVICTORY_BVH_BUILDER=\r\n\
             VICTORY_AMBIENT=0.5\r\nVICTORY_EARLY_DEPTH=\r\nnot a setting=1\r\n",
        );
        let (s, series_s) = settings(&options(), &menu, Some(Path::new("x")), &[]);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert!(series_s);
        // the Series S profile has no picture size of its own
        assert_eq!(get("VICTORY_NATIVE_1440P"), None);
        assert_eq!((get("VICTORY_DLSS_MODE"), get("VICTORY_FRAMEGEN_X")), (Some("performance"), Some("6")));
        assert_eq!(get("VICTORY_TEXTURE_ROOM_PERCENT"), Some("74"));
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("16667"));
        // a switch with a value is set, an empty one unset; the menu's own choices are not switches
        assert_eq!((get("VICTORY_AMBIENT"), get("VICTORY_EARLY_DEPTH")), (Some("0.5"), None));
        assert_eq!(get("VICTORY_BVH_BUILDER"), None);
        assert_eq!(get("VICTORY_MENU_FRAMEGEN"), Some("6"));
    }

    #[test]
    fn the_series_s_picture_sets_the_scene() {
        let get = |s: &BTreeMap<String, String>, k: &str| s.get(k).cloned();
        let s_menu = |more: &str| parse_menu(&format!("VICTORY_MENU_CONSOLE=series-s\r\n{more}"));
        // not saved yet: the DLSS mode's size, and the mode as it was
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=balanced\r\n"), Some(Path::new("x")), &[]);
        assert_eq!(get(&s, "VICTORY_MENU_S_RES").as_deref(), Some("626"));
        assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("balanced"));
        // 540 with DLSS: its performance mode, whatever the DLSS line held
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=quality\r\nVICTORY_MENU_S_RES=540\r\n"), Some(Path::new("x")), &[]);
        assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("performance"));
        assert_eq!(get(&s, "VICTORY_MENU_DLSS").as_deref(), Some("performance"));
        assert_eq!(get(&s, "VICTORY_FSR_PATH"), None);
        // 360 with DLSS: ultra performance
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=quality
VICTORY_MENU_S_RES=360
"), Some(Path::new("x")), &[]);
        assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("ultraperformance"));
        assert_eq!(get(&s, "VICTORY_MENU_S_RES").as_deref(), Some("360"));
        // no DLAA on Series S (its game stops at that scene size): 720 at quality, from the
        // DLSS line, a 1080 saved before, or --dlss dlaa
        for more in ["VICTORY_MENU_DLSS=dlaa\r\n", "VICTORY_MENU_DLSS=dlaa\r\nVICTORY_MENU_S_RES=1080\r\n"] {
            let (s, _) = settings(&options(), &s_menu(more), Some(Path::new("x")), &[]);
            assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("quality"), "{more}");
            assert_eq!((get(&s, "VICTORY_MENU_S_RES").as_deref(), get(&s, "VICTORY_MENU_DLSS").as_deref()), (Some("720"), Some("quality")));
        }
        let mut o = options();
        (o.series_s, o.dlss) = (true, "dlaa".to_owned());
        let (s, series_s) = settings(&o, &[], Some(Path::new("x")), &[]);
        assert!(series_s);
        assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("quality"));
        // Series X keeps it
        let (s, _) = settings(&options(), &parse_menu("VICTORY_MENU_DLSS=dlaa\r\n"), Some(Path::new("x")), &[]);
        assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("dlaa"));
        // without DLSS (off, or no NVIDIA files): the game's 720, never the title's FidelityFX path
        for (more, dir) in [("VICTORY_MENU_DLSS=off\r\nVICTORY_MENU_S_RES=540\r\n", Some(Path::new("x"))), ("VICTORY_MENU_S_RES=540\r\n", None)] {
            let (s, _) = settings(&options(), &s_menu(more), dir, &[]);
            assert_eq!((get(&s, "VICTORY_DLSS"), get(&s, "VICTORY_FSR_PATH"), get(&s, "VICTORY_DLSS_MODE")), (None, None, None));
            assert_eq!(get(&s, "VICTORY_MENU_S_RES").as_deref(), Some("720"));
        }
        // 720 without DLSS: the game as it is
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=off\r\nVICTORY_MENU_S_RES=720\r\n"), None, &[]);
        assert_eq!((get(&s, "VICTORY_FSR_PATH"), get(&s, "VICTORY_DLSS_MODE")), (None, None));
        // Series X: the Series S size changes nothing
        let (s, series_s) = settings(&options(), &parse_menu("VICTORY_MENU_S_RES=540\r\n"), Some(Path::new("x")), &[]);
        assert!(!series_s);
        assert_eq!((get(&s, "VICTORY_DLSS_MODE").as_deref(), get(&s, "VICTORY_FSR_PATH")), (Some("quality"), None));
    }

    #[test]
    fn options_and_set_are_applied() {
        let mut o = options();
        (o.res, o.dlss, o.framegen, o.fps) = ("1080to1440".to_owned(), "off".to_owned(), Some(4), 30);
        o.more = vec!["VICTORY_AMBIENT=0".to_owned(), "VICTORY_NEW = 2".to_owned()];
        let (s, _) = settings(&o, &[], Some(Path::new("x")), &[]);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_RENDER_1080P"), get("VICTORY_NATIVE_1440P")), (Some("1"), None));
        // no DLSS, so no frame generation either
        assert_eq!((get("VICTORY_DLSS"), get("VICTORY_FRAMEGEN")), (None, None));
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("33333"));
        assert_eq!((get("VICTORY_AMBIENT"), get("VICTORY_NEW")), (Some("0"), Some("2")));
    }

    /// AMD's files are offered only to cards without DLSS Frame Generation (or FSR 3 chosen).
    #[test]
    fn cards_with_dlss_frame_generation() {
        use victory_hle::streamline::dlss_framegen_card as fg;
        assert!(fg("NVIDIA GeForce RTX 5070") && fg("NVIDIA GeForce RTX 4070 SUPER") && fg("NVIDIA GeForce RTX 5090 Laptop GPU"));
        assert!(!fg("NVIDIA GeForce RTX 3080 Ti") && !fg("NVIDIA GeForce RTX 2060") && !fg("NVIDIA GeForce GTX 1080"));
        assert!(!fg("AMD Radeon RX 7900 XTX") && !fg("Intel(R) Arc(TM) A770 Graphics") && !fg(""));
        // Workstation cards (#312): Ada and Blackwell have it, Turing and Ampere not.
        assert!(fg("NVIDIA RTX PRO 4000 Blackwell SFF Edition") && fg("NVIDIA RTX 2000 Ada Generation") && fg("NVIDIA RTX 6000 Ada Generation"));
        assert!(!fg("Quadro RTX 5000") && !fg("NVIDIA Quadro RTX 4000") && !fg("NVIDIA RTX A4500") && !fg("NVIDIA RTX A2000 12GB"));
    }

    /// With Microsoft's runtime in place and still below 6.6, Windows 10 is told its floor for
    /// that runtime, not only the driver.
    #[test]
    fn the_runtime_in_place_advice_names_windows_10s_floor() {
        // Windows 10: its version is as likely as the driver (#1035).
        let ten = runtime_in_place_advice(Some(17763));
        assert!(ten.contains("build 17763") && ten.contains("1909") && ten.contains("18363.1350"), "{ten}");
        assert!(ten.contains("update Windows") && ten.contains("graphics driver"), "{ten}");
        // Windows 11, or the build unknown: the driver, as before.
        for build in [Some(22631), None] {
            let other = runtime_in_place_advice(build);
            assert!(other.contains("so it is the graphics driver") && !other.contains("1909"), "{other}");
        }
    }

    /// MFG Unlocker is offered only to RTX 20 and 30 cards.
    #[test]
    fn cards_offered_mfg_unlocker() {
        assert!(older_rtx("NVIDIA GeForce RTX 3080 Ti") && older_rtx("NVIDIA GeForce RTX 2060 SUPER") && older_rtx("NVIDIA GeForce RTX 3050 Laptop GPU"));
        assert!(!older_rtx("NVIDIA GeForce RTX 5070") && !older_rtx("NVIDIA GeForce RTX 4090") && !older_rtx("NVIDIA GeForce GTX 1080"));
        assert!(!older_rtx("NVIDIA RTX A2000") && !older_rtx("AMD Radeon RX 7900 XTX") && !older_rtx(""));
    }

    /// Settings read again after `prepare` clears the others survive it.
    #[test]
    fn paths_and_the_named_card_are_kept() {
        for k in ["VICTORY_HOME", "VICTORY_ADAPTER", "VICTORY_CACHE_DIR", "VICTORY_DATA_DIR"] {
            assert!(KEPT.contains(&k), "{k}");
        }
    }

    /// The F1 menu's restart marker reaches the game through both launchers, and an ordinary
    /// start through PLAY_FRAMEGEN.cmd never carries it.
    #[test]
    fn a_menu_restart_is_carried_to_the_game() {
        assert!(KEPT.contains(&"VICTORY_MENU_RESTART"));
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        let read = ps.find("$menuRestart = $env:VICTORY_MENU_RESTART ").expect("read");
        let clear = ps.find("Get-ChildItem Env:VICTORY_* ").expect("the clear");
        let set = ps.find("if ($menuRestart) { $env:VICTORY_MENU_RESTART = $menuRestart }").expect("set again");
        let game = ps.find("& $victory run $Exe").expect("the game");
        assert!(read < clear && clear < set && set < game, "{read} {clear} {set} {game}");
        let cmd = include_str!("../../../PLAY_FRAMEGEN.cmd");
        let cleared = cmd.find("set \"VICTORY_MENU_RESTART=\"").expect("cleared");
        assert!(cleared < cmd.find(":run").unwrap() && cleared < cmd.find("-File \"%PS1%\" -Mode").unwrap());
    }

    #[test]
    fn stamps_are_dates() {
        assert_eq!(stamp(0), "19700101-000000");
        assert_eq!(stamp(1_795_753_200), "20261127-042000");
        assert_eq!(stamp(951_782_400), "20000229-000000");
    }

    // scripts\report.ps1 (PLAY_FRAMEGEN.cmd report): its own check that a user's and the computer's names, the
    // profile folder, the game's folder and its files' names come out of every line, and that it still finds the
    // lines it counts. Run with Windows' own PowerShell, the one a new PC has.
    #[cfg(windows)]
    #[test]
    fn the_run_report_leaves_out_names_and_paths() {
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/report.ps1");
        let out = std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"])
            .arg(&script)
            .arg("-SelfTest")
            .output()
            .expect("powershell.exe");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text.contains("self-test: ok"), "{text}");
    }

    // The texts the report counts are the game's own (a reworded line would quietly count 0).
    #[test]
    fn the_run_report_counts_the_games_own_lines() {
        let report = include_str!("../../../scripts/report.ps1");
        let host = include_str!("../../../crates/victory-gpu/src/host.rs");
        // No `host\stall.rs` on this line (v1.7's card stall evidence is withdrawn from the stable line): the
        // report still looks for its "card stall evidence:" lines, which then simply never come.
        let streamline = include_str!("../../../crates/victory-gpu/src/streamline.rs");
        let pipeline = include_str!("../../../crates/victory-gpu/src/pipeline/host.rs");
        for (code, text) in [
            (host, "{draws:.0} draws/frame, \\"),
            (host, "dropped {dropped:.0} without a host pipeline ({making} being made) and \\"),
            (host, "{indirect:.0} indirect ("),
            (host, "\"frame times: {} frames, median {:.1} ms, p95 {:.1}, p99 {:.1}, longest {:.1}; {} over 50 ms"),
            (host, "host fence at {completed}, target {target}: no progress for {idle_s} s"),
            (host, "\"host fence: no progress for {idle_s} s"),
            (streamline, "DLSS Frame Generation: {on} presents with it on, {off} off, {shown} frames shown by it"),
            (streamline, "warns the card's memory is past its budget"),
            (streamline, "upscalings kept past the card's memory budget"),
            (pipeline, "\"host pipeline refused\""),
        ] {
            assert!(code.contains(text), "the game no longer writes: {text}");
        }
        for text in [
            "draws/frame, dropped ([\\d.]+) without a host pipeline \\((\\d+) being made\\) and ([\\d.]+) indirect",
            "'no progress for '",
            "'card stall evidence:'",
            "DLSS Frame Generation: (\\d+) presents with it on, (\\d+) off, (\\d+) frames shown by it",
            "'past its budget'",
            "\"past the card's memory budget\"",
            "frame times: (\\d+) frames, median",
        ] {
            assert!(report.contains(text), "report.ps1 no longer looks for: {text}");
        }
        let launcher = include_str!("../../../PLAY_FRAMEGEN.cmd");
        assert!(launcher.contains("if /i \"%~1\"==\"report\"") && launcher.contains("scripts\\report.ps1"));
        assert!(
            launcher.contains("if \"%PICK%\"==\"\" set \"PICK=3\"")
                && launcher.contains("if /i \"%PICK%\"==\"R\" goto :report")
        );
        let alone = include_str!("../../../REPORT.cmd");
        assert!(alone.contains("scripts\\report.ps1") && alone.contains("extract the WHOLE zip first"));
        assert!(alone.trim_end().ends_with("pause"));
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        assert!(ps.contains("double-click REPORT.cmd (or PLAY_FRAMEGEN.cmd report)'"));
    }

    /// RTX 5060 8 GB + 4x MFG sets VICTORY_TEXTURE_ROOM_PERCENT=74; CARD8's 80 must
    /// never raise 74 -> 80, while still lowering 90/86 -> 80 and setting VICTORY_VRAM_TIGHT=1.
    #[test]
    fn card8_never_clobbers_4x_fg_texture_room_upward_and_enables_vram_tight() {
        let dir = Some(Path::new("x"));
        assert!(CARD8.contains(&("VICTORY_VRAM_TIGHT", "1")));

        // 4x MFG on 8 GB card: 74 must stay 74 (NOT overwritten upward to 80!), VRAM_TIGHT=1 set.
        let mut o4 = options();
        o4.framegen = Some(4);
        let (s4, _) = settings(&o4, &[], dir, CARD8);
        assert_eq!(s4.get("VICTORY_TEXTURE_ROOM_PERCENT").map(String::as_str), Some("74"));
        assert_eq!(s4.get("VICTORY_VRAM_TIGHT").map(String::as_str), Some("1"));

        // 2x FG on 8 GB card: 90 is lowered to 80, VRAM_TIGHT=1 set.
        let mut o2 = options();
        o2.framegen = Some(2);
        let (s2, _) = settings(&o2, &[], dir, CARD8);
        assert_eq!(s2.get("VICTORY_TEXTURE_ROOM_PERCENT").map(String::as_str), Some("80"));
        assert_eq!(s2.get("VICTORY_VRAM_TIGHT").map(String::as_str), Some("1"));

        // User victory-settings.txt still overrides CARD8.
        let menu = parse_menu("VICTORY_VRAM_TIGHT=0\r\nVICTORY_TEXTURE_ROOM_PERCENT=85\r\n");
        let (su, _) = settings(&o4, &menu, dir, CARD8);
        assert_eq!(su.get("VICTORY_VRAM_TIGHT").map(String::as_str), Some("0"));
        assert_eq!(su.get("VICTORY_TEXTURE_ROOM_PERCENT").map(String::as_str), Some("85"));

        // PowerShell Set-Card8Settings parity: 74 stays 74, 90 -> 80, unset -> 80, VRAM_TIGHT=1.
        let got = powershell(&format!(
            "{}\r\n\
             $c8 = [ordered]@{{ VICTORY_TEXTURE_ROOM_PERCENT = '80'; VICTORY_WINDOWS_BAR_MB = '0'; VICTORY_VRAM_TIGHT = '1' }}\r\n\
             $s74 = @{{ VICTORY_TEXTURE_ROOM_PERCENT = '74' }}; Set-Card8Settings $s74 $c8\r\n\
             $s90 = @{{ VICTORY_TEXTURE_ROOM_PERCENT = '90' }}; Set-Card8Settings $s90 $c8\r\n\
             $s0 = @{{}}; Set-Card8Settings $s0 $c8\r\n\
             \"$($s74.VICTORY_TEXTURE_ROOM_PERCENT)|$($s74.VICTORY_VRAM_TIGHT)|$($s90.VICTORY_TEXTURE_ROOM_PERCENT)|$($s0.VICTORY_TEXTURE_ROOM_PERCENT)\"",
            foxhound_functions()
        ));
        assert_eq!(got, "74|1|80|80");
    }

    /// Auto-16GB RAM detection (<20,480 MB), CLI flags (--ram-16gb / --no-ram-16gb),
    /// user victory-settings.txt precedence, PowerShell table/flag parity, and
    /// launch-checks.ps1 commit-headroom advisory (<36 GB on <=20 GB RAM PCs).
    #[test]
    fn ram16_auto_detection_cli_flags_override_and_powershell_parity() {
        let mut o = options();
        assert!(ram16_auto_on(&o, Some(16_200)) && ram16_auto_on(&o, Some(20_479)));
        assert!(!ram16_auto_on(&o, Some(20_480)) && !ram16_auto_on(&o, Some(32_768)) && !ram16_auto_on(&o, None));
        o.ram_16gb = true;
        assert!(ram16_auto_on(&o, Some(65_536)) && ram16_auto_on(&o, None));
        o.no_ram_16gb = true;
        assert!(!ram16_auto_on(&o, Some(16_200)) && !ram16_auto_on(&o, None));
        o.ram_16gb = false;
        assert!(!ram16_auto_on(&o, Some(16_200)));

        // Physical RAM probe works on Windows.
        assert!(total_ram_mb().is_some_and(|mb| mb >= 1024));

        // Kept over a restart (--no-ram-16gb over --ram-16gb) and parsed by clap.
        o.ram_16gb = true;
        assert!(restart_args(&o, Path::new("g.exe")).ends_with(" --no-ram-16gb"));
        o.no_ram_16gb = false;
        assert!(restart_args(&o, Path::new("g.exe")).ends_with(" --ram-16gb"));
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            play: Play,
        }
        assert!(Line::try_parse_from(["x", "--ram-16gb"]).unwrap().play.ram_16gb);
        assert!(Line::try_parse_from(["x", "--no-ram-16gb"]).unwrap().play.no_ram_16gb);

        // Layers the 16 GB RAM savings (including VICTORY_SEND_MOST_MB=128, kept off on >=20 GiB PCs);
        // victory-settings.txt NAME=0 / empty still wins.
        let dir = Some(Path::new("x"));
        let (plain, _) = settings_with(&options(), &[], dir, &[], &[], None, false);
        assert_eq!(plain.get("VICTORY_SEND_MOST_MB"), None);
        let (s, _) = settings_with(&options(), &[], dir, &[], RAM16_AUTO, None, false);
        assert_eq!(s.get("VICTORY_NO_MIRROR").map(String::as_str), Some("1"));
        assert_eq!(s.get("VICTORY_TEX_COPIES_RELEASE").map(String::as_str), Some("1"));
        assert_eq!(s.get("VICTORY_TEXTURE_SUPERSEDED").map(String::as_str), Some("1"));
        assert_eq!(s.get("VICTORY_SEND_MOST_MB").map(String::as_str), Some("128"));
        let menu = parse_menu("VICTORY_NO_MIRROR=0\r\nVICTORY_TEXTURE_SUPERSEDED=\r\nVICTORY_SEND_MOST_MB=0\r\n");
        let (su, _) = settings_with(&options(), &menu, dir, &[], RAM16_AUTO, None, false);
        assert_eq!(su.get("VICTORY_NO_MIRROR").map(String::as_str), Some("0"));
        assert_eq!(su.get("VICTORY_TEX_COPIES_RELEASE").map(String::as_str), Some("1"));
        assert_eq!(su.get("VICTORY_TEXTURE_SUPERSEDED"), None);
        assert_eq!(su.get("VICTORY_SEND_MOST_MB").map(String::as_str), Some("0"));

        // Console line formatting.
        let mut o = options();
        assert!(ram16_auto_line(&o, Some(16_384)).unwrap().contains("are on (--no-ram-16gb turns it off)"));
        assert_eq!(ram16_auto_line(&o, Some(32_768)), None);
        o.ram_16gb = true;
        assert_eq!(ram16_auto_line(&o, Some(32_768)).as_deref(), Some("Automatic 16 GB RAM savings are on (asked with --ram-16gb)."));
        o.no_ram_16gb = true;
        assert!(ram16_auto_line(&o, Some(16_384)).unwrap().contains("are off (--no-ram-16gb)"));

        // PowerShell parity: launch-checks.ps1 threshold + commit advisory, play-foxhound.ps1 table + flags.
        let checks = include_str!("../../../scripts/launch-checks.ps1");
        assert!(checks.contains(&format!("$ram16BelowMB = {RAM16_BELOW_MB}")));
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        assert!(ps.contains("[switch]$Ram16GB,") && ps.contains("[switch]$NoRam16GB,"));
        let table = ps.split("$ram16Auto = [ordered]@{").nth(1).and_then(|t| t.split('}').next()).expect("$ram16Auto table");
        let rows: Vec<&str> = table.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
        let want: Vec<String> = RAM16_AUTO.iter().map(|(k, v)| format!("{k} = '{v}'")).collect();
        assert_eq!(rows, want);

        let checks_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/launch-checks.ps1");
        let path = checks_path.to_string_lossy().replace('\'', "''");
        let got = powershell(&format!(
            ". '{path}'; \
             $a = Get-Ram16CommitAdvisory 16 24; \
             $b = Get-Ram16CommitAdvisory 16 36; \
             $c = Get-Ram16CommitAdvisory 20 35.5; \
             $d = Get-Ram16CommitAdvisory 32 24; \
             \"$([bool]$a)|$([bool]$b)|$([bool]$c)|$([bool]$d)|$($a -match '24-32 GB')|$($a -match 'browsers')\""
        ));
        assert_eq!(got, "True|False|True|False|True|True");
    }

    /// Mode 16 (`--ram16` / `VICTORY_RAM16_PROFILE=1`): GPU-VRAM-aware and FG-aware
    /// VRAM/BAR tuning across 6 GB, 8 GB, 10-12 GB, 16-24 GB, and unknown GPUs,
    /// AMD FSR 4 FG detection (`VICTORY_FSR_FRAMEGEN=4` with `$noDlss=$true, $pcFsr=$true`),
    /// and 100% parity against `scripts/play-foxhound.ps1`'s `$ram16Settings`,
    /// `Test-Ram16FgOn`, `Set-Card8Settings`, and `Set-Ram16Settings`.
    #[test]
    fn ram16_profile_adaptive_vram_bar_balance_fsr4_fg_and_powershell_parity() {
        let dir = Some(Path::new("x"));
        fn get<'a>(s: &'a BTreeMap<String, String>, k: &str) -> Option<&'a str> {
            s.get(k).map(String::as_str)
        }

        // Activation via --ram16, victory-settings.txt, or env (menu wins over env).
        assert!(!ram16_profile_on(&options(), &[], None));
        assert!(ram16_profile_on(&options(), &[], Some("1")));
        assert!(!ram16_profile_on(&options(), &parse_menu("VICTORY_RAM16_PROFILE=0\r\n"), Some("1")));
        assert!(ram16_profile_on(&options(), &parse_menu("VICTORY_RAM16_PROFILE=1\r\n"), Some("0")));
        assert!(KEPT.contains(&"VICTORY_RAM16_PROFILE"));

        // CLI flag + restart persistence.
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            play: Play,
        }
        let parsed = Line::try_parse_from(["x", "--ram16"]).unwrap().play;
        assert!(parsed.ram16);
        assert!(restart_args(&parsed, Path::new(r"C:\g.exe")).contains(" --ram16"));

        // 1. 8 GB GPU (e.g. RTX 5070 Laptop 8 GB = 8151 MB) + Mode 16 + FG OFF.
        let mut o = options();
        o.ram16 = true;
        o.framegen = Some(2); // Mode 16 defaults FG OFF unless F1 menu explicitly enables it
        let (s, series_s) = settings_for_profile(&o, &[], dir, CARD8, &[], None, false, Some(8_151), true);
        assert!(series_s);
        assert_eq!(get(&s, "VICTORY_FRAMEGEN"), None);
        assert_eq!(get(&s, "VICTORY_TEXTURE_ROOM_PERCENT"), Some("92"));
        assert_eq!(get(&s, "VICTORY_TEXTURE_KEEP_FREE_MB"), Some("256"));
        assert_eq!(get(&s, "VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB"), Some("256"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_MB"), Some("1280"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), Some("88"));
        assert_eq!(get(&s, "VICTORY_PIPELINE_WORKERS"), Some("6"));
        assert_eq!(get(&s, "VICTORY_ALLOCATOR_TRIM"), Some("1"));
        assert_eq!(get(&s, "VICTORY_ALLOCATOR_TRIM_S"), Some("15"));
        assert_eq!(get(&s, "VICTORY_SEND_MOST_MB"), Some("128"));
        assert_eq!(get(&s, "VICTORY_SEND_SPARE_MB"), Some("128"));
        assert_eq!(get(&s, "VICTORY_EXACT_POOL_MB"), Some("64"));
        assert_eq!(get(&s, "VICTORY_UPLOAD_POOL_MB"), Some("128"));
        assert_eq!(get(&s, "VICTORY_VRAM_TIGHT"), Some("1"));
        assert_eq!(get(&s, "VICTORY_DSTORAGE_STAGING_MB"), None);

        // 2. 6 GB GPU (6144 MB) + Mode 16 + FG OFF: conservative 90% room, 512 MB BAR (85% ceiling).
        let (s, _) = settings_for_profile(&o, &[], dir, CARD8, &[], None, false, Some(6_144), true);
        assert_eq!(get(&s, "VICTORY_TEXTURE_ROOM_PERCENT"), Some("90"));
        assert_eq!(get(&s, "VICTORY_TEXTURE_KEEP_FREE_MB"), Some("256"));
        assert_eq!(get(&s, "VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB"), Some("256"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_MB"), Some("512"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), Some("85"));

        // 3. 12 GB GPU (12282 MB) + Mode 16 + FG OFF: uncapped room, 1536 MB BAR (88% ceiling), VRAM_TIGHT=1.
        let (s, _) = settings_for_profile(&o, &[], dir, &[], &[], None, false, Some(12_282), true);
        assert_eq!(get(&s, "VICTORY_TEXTURE_ROOM_PERCENT"), None);
        assert_eq!(get(&s, "VICTORY_TEXTURE_KEEP_FREE_MB"), None);
        assert_eq!(get(&s, "VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB"), Some("512"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_MB"), Some("1536"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), Some("88"));
        assert_eq!(get(&s, "VICTORY_VRAM_TIGHT"), Some("1"));
        assert_eq!(get(&s, "VICTORY_SEND_MOST_MB"), Some("128"));

        // 4. 16 GB / 24 GB GPU + Mode 16 + FG OFF: uncapped room, 2048 MB BAR (88% ceiling).
        for vram in [16_384u64, 24_576] {
            let (s, _) = settings_for_profile(&o, &[], dir, &[], &[], None, false, Some(vram), true);
            assert_eq!(get(&s, "VICTORY_TEXTURE_ROOM_PERCENT"), None, "vram={vram}");
            assert_eq!(get(&s, "VICTORY_TEXTURE_KEEP_FREE_MB"), None, "vram={vram}");
            assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_MB"), Some("2048"), "vram={vram}");
            assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), Some("88"), "vram={vram}");
            assert_eq!(get(&s, "VICTORY_VRAM_TIGHT"), Some("1"), "vram={vram}");
        }

        // 5. Unknown VRAM (None) + Mode 16 + FG OFF: safe conservative 90% / 256 / 512 BAR / 85%.
        let (s, _) = settings_for_profile(&o, &[], dir, &[], &[], None, false, None, true);
        assert_eq!(get(&s, "VICTORY_TEXTURE_ROOM_PERCENT"), Some("90"));
        assert_eq!(get(&s, "VICTORY_TEXTURE_KEEP_FREE_MB"), Some("256"));
        assert_eq!(get(&s, "VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB"), Some("256"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_MB"), Some("512"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), Some("85"));

        // 6. 8 GB GPU + Mode 16 + 2x DLSS FG ON in F1: keeps 80% room, 512 keep-free, BAR=0.
        let menu_fg2 = parse_menu("VICTORY_MENU_FRAMEGEN=2\r\n");
        let (s, _) = settings_for_profile(&o, &menu_fg2, dir, CARD8, &[], None, false, Some(8_151), true);
        assert_eq!(get(&s, "VICTORY_FRAMEGEN"), Some("1"));
        assert_eq!(get(&s, "VICTORY_TEXTURE_ROOM_PERCENT"), Some("80"));
        assert_eq!(get(&s, "VICTORY_TEXTURE_KEEP_FREE_MB"), Some("512"));
        assert_eq!(get(&s, "VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB"), Some("512"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_MB"), Some("0"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), None);

        // 7. 8 GB GPU + Mode 16 + 4x DLSS MFG ON in F1: keeps 74% room, 512 keep-free, BAR=0.
        let menu_fg4 = parse_menu("VICTORY_MENU_FRAMEGEN=4\r\n");
        let (s, _) = settings_for_profile(&o, &menu_fg4, dir, CARD8, &[], None, false, Some(8_151), true);
        assert_eq!(get(&s, "VICTORY_TEXTURE_ROOM_PERCENT"), Some("74"));
        assert_eq!(get(&s, "VICTORY_TEXTURE_KEEP_FREE_MB"), Some("512"));
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_MB"), Some("0"));

        // 8. 12 GB GPU + Mode 16 + 2x DLSS FG ON in F1: keeps FG's 90% room, no keep-free, BAR=0.
        let (s, _) = settings_for_profile(&o, &menu_fg2, dir, &[], &[], None, false, Some(12_282), true);
        assert_eq!(get(&s, "VICTORY_TEXTURE_ROOM_PERCENT"), Some("90"));
        assert_eq!(get(&s, "VICTORY_TEXTURE_KEEP_FREE_MB"), None);
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_MB"), Some("0"));

        // 9. AMD RDNA 2/3/4 FSR 4 + Mode 16: FG ON (VICTORY_FSR_FRAMEGEN=4) MUST keep BAR=0
        //    and FG's 80% room headroom (never misclassified as FG-OFF with BAR=1280..2048!).
        let mut o_amd = options();
        o_amd.ram16 = true;
        let mut menu_amd_fg = parse_menu("VICTORY_MENU_FRAMEGEN=2\r\n");
        apply_amd_fsr4_choice(&mut o_amd, &mut menu_amd_fg, Some("AMD Radeon RX 7600"));
        let (s8, _) = settings_for_profile(&o_amd, &menu_amd_fg, None, CARD8, &[], Some("AMD Radeon RX 7600"), false, Some(8_192), true);
        assert_eq!(get(&s8, "VICTORY_PC_FSR"), Some("1"));
        assert_eq!(get(&s8, "VICTORY_FSR_FRAMEGEN"), Some("4"));
        assert_eq!(get(&s8, "VICTORY_WINDOWS_BAR_MB"), Some("0"));
        assert_eq!(get(&s8, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), None);
        assert_eq!(get(&s8, "VICTORY_TEXTURE_ROOM_PERCENT"), Some("80"));
        assert_eq!(get(&s8, "VICTORY_TEXTURE_KEEP_FREE_MB"), Some("512"));

        let mut o_amd16 = options();
        o_amd16.ram16 = true;
        let mut menu_amd16_fg = parse_menu("VICTORY_MENU_FRAMEGEN=2\r\n");
        apply_amd_fsr4_choice(&mut o_amd16, &mut menu_amd16_fg, Some("AMD Radeon RX 9070 XT"));
        let (s16, _) = settings_for_profile(&o_amd16, &menu_amd16_fg, None, &[], &[], Some("AMD Radeon RX 9070 XT"), false, Some(16_384), true);
        assert_eq!(get(&s16, "VICTORY_PC_FSR"), Some("1"));
        assert_eq!(get(&s16, "VICTORY_FSR_FRAMEGEN"), Some("4"));
        assert_eq!(get(&s16, "VICTORY_WINDOWS_BAR_MB"), Some("0"));
        assert_eq!(get(&s16, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), None);
        assert_eq!(get(&s16, "VICTORY_TEXTURE_ROOM_PERCENT"), Some("80"));
        assert_eq!(get(&s16, "VICTORY_TEXTURE_KEEP_FREE_MB"), None);

        // AMD FSR 4 + Mode 16 + FG OFF keeps full 2048 MB BAR offload on 16 GB Radeon.
        let (s16_off, _) = settings_for_profile(&o_amd16, &[], None, &[], &[], Some("AMD Radeon RX 9070 XT"), false, Some(16_384), true);
        assert_eq!(get(&s16_off, "VICTORY_FSR_FRAMEGEN"), None);
        assert_eq!(get(&s16_off, "VICTORY_WINDOWS_BAR_MB"), Some("2048"));
        assert_eq!(get(&s16_off, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), Some("88"));

        // Non-DLSS, non-PC-FSR card (GTX 1080 8 GB) + Mode 16 stays FG-OFF even if streamline dir exists.
        let (sgtx, _) = settings_for_profile(&o, &menu_fg2, dir, CARD8, &[], Some("NVIDIA GeForce GTX 1080"), false, Some(8_192), true);
        assert_eq!(get(&sgtx, "VICTORY_WINDOWS_BAR_MB"), Some("1280"));
        assert_eq!(get(&sgtx, "VICTORY_WINDOWS_BAR_CEIL_PERCENT"), Some("88"));

        // 10. Explicit user overrides in victory-settings.txt and --set still win over Mode 16.
        let mut o_ov = o.clone();
        o_ov.more = vec!["VICTORY_WINDOWS_BAR_MB=0".to_owned()];
        let menu_ov = parse_menu("VICTORY_TEXTURE_ROOM_PERCENT=88\r\nVICTORY_TEXTURE_KEEP_FREE_MB=\r\nVICTORY_VRAM_TIGHT=0\r\n");
        let (s, _) = settings_for_profile(&o_ov, &menu_ov, dir, CARD8, &[], None, false, Some(8_151), true);
        assert_eq!(get(&s, "VICTORY_TEXTURE_ROOM_PERCENT"), Some("88"));
        assert_eq!(get(&s, "VICTORY_TEXTURE_KEEP_FREE_MB"), None);
        assert_eq!(get(&s, "VICTORY_WINDOWS_BAR_MB"), Some("0"));
        assert_eq!(get(&s, "VICTORY_VRAM_TIGHT"), Some("0"));

        // 11. PowerShell $ram16Settings table parity + live powershell.exe execution parity
        //     of Test-Ram16FgOn, Set-Card8Settings & Set-Ram16Settings across every VRAM tier and FG state.
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        let table = ps
            .split("$ram16Settings = [ordered]@{")
            .nth(1)
            .and_then(|t| t.split('}').next())
            .expect("$ram16Settings table");
        let rows: Vec<&str> = table.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
        let want: Vec<String> = RAM16_PROFILE.iter().map(|(k, v)| format!("{k} = '{v}'")).collect();
        assert_eq!(rows, want);

        let got = powershell(&format!(
            "{}\r\n\
             $c8 = [ordered]@{{ VICTORY_TEXTURE_ROOM_PERCENT='80'; VICTORY_WINDOWS_BAR_MB='0'; VICTORY_VRAM_TIGHT='1' }}\r\n\
             $r16 = [ordered]@{{ VICTORY_PIPELINE_WORKERS='6'; VICTORY_ALLOCATOR_TRIM='1'; VICTORY_ALLOCATOR_TRIM_S='15'; VICTORY_SEND_MOST_MB='128'; VICTORY_SEND_SPARE_MB='128'; VICTORY_EXACT_POOL_MB='64'; VICTORY_UPLOAD_POOL_MB='128'; VICTORY_VRAM_TIGHT='1' }}\r\n\
             $fgChecks = @(\r\n\
               (Test-Ram16FgOn @{{ VICTORY_FSR_FRAMEGEN='4' }} $true $true),\r\n\
               (Test-Ram16FgOn @{{ VICTORY_FSR_FRAMEGEN='1' }} $false $false),\r\n\
               (Test-Ram16FgOn @{{ VICTORY_FRAMEGEN='1' }} $false $false),\r\n\
               (Test-Ram16FgOn @{{ VICTORY_VFG_X='2' }} $false $false),\r\n\
               (Test-Ram16FgOn @{{ VICTORY_FRAMEGEN='1' }} $true $false),\r\n\
               (Test-Ram16FgOn @{{}} $true $true)\r\n\
             ) -join ','\r\n\
             \"fg=$fgChecks\"\r\n\
             $cases = @(\r\n\
               @('6gb-off', 6144, $true, $false, ''),\r\n\
               @('8gb-off', 8151, $true, $false, ''),\r\n\
               @('12gb-off', 12282, $false, $false, ''),\r\n\
               @('16gb-off', 16384, $false, $false, ''),\r\n\
               @('unk-off', 0, $false, $false, ''),\r\n\
               @('8gb-fg2', 8151, $true, $true, '90'),\r\n\
               @('8gb-fg4', 8151, $true, $true, '74'),\r\n\
               @('12gb-fg2', 12282, $false, $true, '90'),\r\n\
               @('amd16-fsr4', 16384, $false, $true, '80')\r\n\
             )\r\n\
             foreach ($c in $cases) {{\r\n\
               $s = @{{ VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB='512'; VICTORY_WINDOWS_BAR_MB='0' }}\r\n\
               if ($c[4]) {{ $s.VICTORY_TEXTURE_ROOM_PERCENT = $c[4] }}\r\n\
               if ($c[2]) {{ Set-Card8Settings $s $c8 }}\r\n\
               Set-Ram16Settings $s $r16 $c[1] $c[2] $c[3]\r\n\
               $keys = 'VICTORY_TEXTURE_ROOM_PERCENT','VICTORY_TEXTURE_KEEP_FREE_MB','VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB','VICTORY_WINDOWS_BAR_MB','VICTORY_WINDOWS_BAR_CEIL_PERCENT','VICTORY_PIPELINE_WORKERS','VICTORY_ALLOCATOR_TRIM','VICTORY_ALLOCATOR_TRIM_S','VICTORY_SEND_MOST_MB','VICTORY_SEND_SPARE_MB','VICTORY_EXACT_POOL_MB','VICTORY_UPLOAD_POOL_MB','VICTORY_VRAM_TIGHT'\r\n\
               $vals = $keys | ForEach-Object {{ if ($s.ContainsKey($_)) {{ $s[$_] }} else {{ '-' }} }}\r\n\
               \"$($c[0])=$($vals -join ',')\"\r\n\
             }}",
            foxhound_functions()
        ));
        assert_eq!(
            got.lines().collect::<Vec<_>>(),
            [
                "fg=True,True,True,True,False,False",
                "6gb-off=90,256,256,512,85,6,1,15,128,128,64,128,1",
                "8gb-off=92,256,256,1280,88,6,1,15,128,128,64,128,1",
                "12gb-off=-,-,512,1536,88,6,1,15,128,128,64,128,1",
                "16gb-off=-,-,512,2048,88,6,1,15,128,128,64,128,1",
                "unk-off=90,256,256,512,85,6,1,15,128,128,64,128,1",
                "8gb-fg2=80,512,512,0,-,6,1,15,128,128,64,128,1",
                "8gb-fg4=74,512,512,0,-,6,1,15,128,128,64,128,1",
                "12gb-fg2=90,-,512,0,-,6,1,15,128,128,64,128,1",
                "amd16-fsr4=80,-,512,0,-,6,1,15,128,128,64,128,1",
            ]
        );
    }

    /// Full v2.3 parity between `play.rs` `SETTINGS` and `scripts/play-foxhound.ps1` `$settings`
    /// (differing ONLY by `VICTORY_PRELOAD_AUTO = '1'` in PowerShell), plus all zero-stutter
    /// defaults (RT-OFF unset rules, `VICTORY_SEND_MOST_MB=128` restricted to 16 GB RAM,
    /// `VICTORY_VRAM_TIGHT=1` restricted to CARD8/RAM16_PROFILE, `VICTORY_AMBIENT_SPECULAR=0`,
    /// all 20 proven CPU switches + `VICTORY_INDIRECT_POOL=1` ON, `VICTORY_RAYMISS_KEEP=0`,
    /// `VICTORY_PRESENT_OVERLAP` OFF/unset, and `VICTORY_UPLOAD_GUARD` / `VICTORY_PLACED_COPIED` /
    /// `VICTORY_THIN_UPLOAD_ORDER` kept strictly opt-in even under `VICTORY_HW_RT=1`).
    #[test]
    fn v23_verified_defaults_zero_stutter_rules_and_full_powershell_parity() {
        let dir = Some(Path::new("x"));
        let (s, _) = settings(&options(), &[], dir, &[]);
        let get = |k: &str| s.get(k).map(String::as_str);

        // No duplicate keys in SETTINGS.
        let mut rs_map = BTreeMap::new();
        for &(k, v) in SETTINGS {
            assert!(rs_map.insert(k.to_owned(), v.to_owned()).is_none(), "duplicate SETTINGS key {k}");
        }

        // Exact 1-to-1 parity with `$settings` in scripts/play-foxhound.ps1
        // (except VICTORY_PRELOAD_AUTO = '1' which stays PowerShell-only).
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        let ps_block = ps
            .split("$settings = @{")
            .nth(1)
            .and_then(|t| t.split("\n}").next())
            .expect("$settings table");
        let mut ps_map = BTreeMap::new();
        for line in ps_block.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            for item in trimmed.split(';') {
                let item = item.trim();
                if item.is_empty() {
                    continue;
                }
                let (k, v) = item.split_once('=').unwrap_or_else(|| panic!("bad $settings entry: {item}"));
                let k = k.trim().to_owned();
                let v = v.trim().trim_matches('\'').to_owned();
                assert!(ps_map.insert(k.clone(), v).is_none(), "duplicate $settings key {k}");
            }
        }
        assert_eq!(ps_map.remove("VICTORY_PRELOAD_AUTO").as_deref(), Some("1"));
        assert_eq!(rs_map, ps_map, "play.rs SETTINGS and play-foxhound.ps1 $settings must match 100%");

        // Landmine #5: ambient specular off, matching rt-tester-6.
        assert_eq!(get("VICTORY_AMBIENT_SPECULAR"), Some("0"));

        // All 50 verified RT-OFF/shared (incl. all 20 CPU switches) + 8 RT-ON-only switches.
        for &(k, v) in &[
            ("VICTORY_DLSSG_FIX_CONSTANTS", "1"),
            ("VICTORY_PARTLY_CLAMP", "1"),
            ("VICTORY_NEUTRAL_ALL_KINDS", "1"),
            ("VICTORY_AMBIENT_FILTER", "2"),
            ("VICTORY_STATE_SYNC_FIX", "1"),
            ("VICTORY_SPLIT_HEAP_SYNC", "1"),
            ("VICTORY_DESC_DEFER_CLEAR", "1"),
            ("VICTORY_KEEP_SHOWN_SAFE", "1"),
            ("VICTORY_DESC_PAGE_BOUNDARY", "1"),
            ("VICTORY_TEX_SLOT_SAFE", "1"),
            ("VICTORY_AHEAD_FINISH_SAFE", "1"),
            ("VICTORY_TEXPAR_BATCH_SAFE", "1"),
            ("VICTORY_ALIAS_CACHE_SAFE", "1"),
            ("VICTORY_RES_RETRY_TRANSIENT", "1"),
            ("VICTORY_AMBIENT_FAST", "1"),
            ("VICTORY_AMBIENT_HOLD", "0.6"),
            ("VICTORY_AMBIENT_GUARD", "1"),
            ("VICTORY_AMBIENT_AIR_ROOM", "1"),
            ("VICTORY_VEHICLE_STREAM_SAFE", "1"),
            ("VICTORY_RESIDENT_FAST", "1"),
            ("VICTORY_CACHE_DIET", "1"),
            ("VICTORY_NO_MIRROR", "1"),
            ("VICTORY_TEX_COPIES_RELEASE", "1"),
            ("VICTORY_TEXTURE_SUPERSEDED", "1"),
            ("VICTORY_LIST_FAST_V2", "1"),
            ("VICTORY_REFRESH_FAST", "1"),
            ("VICTORY_SUBMIT_STEPS_FAST", "1"),
            ("VICTORY_WIDE_FAST", "1"),
            ("VICTORY_RELAY_HITCH_FIX", "1"),
            ("VICTORY_INPUT_FAST", "1"),
            ("VICTORY_SUBMIT_HOTPATH_V2", "1"),
            ("VICTORY_LIST_WORKERS_SMART", "1"),
            ("VICTORY_HLE_FAST", "1"),
            ("VICTORY_TEX_SIMD_FAST", "1"),
            ("VICTORY_WC_STREAM_FAST", "1"),
            ("VICTORY_SENDER_FAST", "1"),
            ("VICTORY_COMPARE_FETCH_FAST", "1"),
            ("VICTORY_REMAP_FAST", "1"),
            ("VICTORY_WATCH_ASK_FAST", "1"),
            ("VICTORY_PM4_FAST", "1"),
            ("VICTORY_PSO_LOOKUP_FAST", "1"),
            ("VICTORY_INDIRECT_HEAP_FAST", "1"),
            ("VICTORY_DESC_SLOT_FAST", "1"),
            ("VICTORY_REFLEX_BOOST", "1"),
            ("VICTORY_ALIAS_CAST", "1"),
            ("VICTORY_CLAMP_AHEAD", "1"),
            ("VICTORY_INDOOR_BLOOM_FIX", "1"),
            ("VICTORY_HYBRID_PCORE", "1"),
            ("VICTORY_X3D_CCD_PIN", "1"),
            ("VICTORY_SLOT_EVICT_ON_FULL", "1"),
            ("VICTORY_INDIRECT_POOL", "1"),
            ("VICTORY_RAYMISS_KEEP", "0"),
            ("VICTORY_RT_SHADOW_FIX", "1"),
            ("VICTORY_HWRT_MIN_T", "1"),
            ("VICTORY_HW_RT_FAST_LOAD", "1"),
            ("VICTORY_HW_RT_SKIN_SYNC", "1"),
            ("VICTORY_HW_RT_EVICT_SAFE", "1"),
            ("VICTORY_HW_RT_PERF", "1"),
            ("VICTORY_REFLECT_SHADERS", "rt"),
            ("VICTORY_EXACT64", "rt"),
        ] {
            assert_eq!(get(k), Some(v), "{k}");
        }

        // Critical zero-stutter unset rules on >=24 GB / 12-24 GB RT-OFF Mode 3.
        for unset in [
            "VICTORY_HW_RT",
            "VICTORY_PLACED_WAIT",
            "VICTORY_UPLOAD_GUARD",
            "VICTORY_PLACED_COPIED",
            "VICTORY_THIN_UPLOAD_ORDER",
            "VICTORY_SEND_MOST_MB",
            "VICTORY_VRAM_TIGHT",
            "VICTORY_PRESENT_OVERLAP",
        ] {
            assert_eq!(get(unset), None, "{unset} must stay unset in default Mode 3");
        }

        // VICTORY_UPLOAD_GUARD, VICTORY_PLACED_COPIED, & VICTORY_THIN_UPLOAD_ORDER are NOT
        // auto-forced under VICTORY_HW_RT=1 (stay strictly opt-in via victory-settings.txt / --set),
        // while VICTORY_RAYMISS_KEEP=0, VICTORY_INDIRECT_POOL=1, VICTORY_REFLECT_SHADERS=rt, and
        // VICTORY_EXACT64=rt remain active.
        let (rt_on, _) = settings(&options(), &parse_menu("VICTORY_HW_RT=1\r\n"), dir, &[]);
        assert_eq!(rt_on.get("VICTORY_UPLOAD_GUARD"), None);
        assert_eq!(rt_on.get("VICTORY_PLACED_COPIED"), None);
        assert_eq!(rt_on.get("VICTORY_THIN_UPLOAD_ORDER"), None);
        assert_eq!(rt_on.get("VICTORY_RAYMISS_KEEP").map(String::as_str), Some("0"));
        assert_eq!(rt_on.get("VICTORY_INDIRECT_POOL").map(String::as_str), Some("1"));
        assert_eq!(rt_on.get("VICTORY_REFLECT_SHADERS").map(String::as_str), Some("rt"));
        assert_eq!(rt_on.get("VICTORY_EXACT64").map(String::as_str), Some("rt"));
        let (rt_ov, _) = settings(
            &options(),
            &parse_menu(
                "VICTORY_HW_RT=1\r\nVICTORY_UPLOAD_GUARD=1\r\nVICTORY_PLACED_COPIED=1\r\nVICTORY_THIN_UPLOAD_ORDER=1\r\n",
            ),
            dir,
            &[],
        );
        assert_eq!(rt_ov.get("VICTORY_UPLOAD_GUARD").map(String::as_str), Some("1"));
        assert_eq!(rt_ov.get("VICTORY_PLACED_COPIED").map(String::as_str), Some("1"));
        assert_eq!(rt_ov.get("VICTORY_THIN_UPLOAD_ORDER").map(String::as_str), Some("1"));

        // PowerShell Set-HwRtDefaults parity (stays opt-in under VICTORY_HW_RT=1).
        let got = powershell(&format!(
            "{}\r\n\
             $s0 = @{{}}; Set-HwRtDefaults $s0 ([ordered]@{{}}) @{{}}\r\n\
             $s1 = @{{ VICTORY_HW_RT='1' }}; Set-HwRtDefaults $s1 ([ordered]@{{ VICTORY_HW_RT='1' }}) @{{}}\r\n\
             $s2 = @{{ VICTORY_HW_RT='1'; VICTORY_UPLOAD_GUARD='1'; VICTORY_PLACED_COPIED='1'; VICTORY_THIN_UPLOAD_ORDER='1' }}; Set-HwRtDefaults $s2 ([ordered]@{{ VICTORY_HW_RT='1'; VICTORY_UPLOAD_GUARD='1'; VICTORY_PLACED_COPIED='1'; VICTORY_THIN_UPLOAD_ORDER='1' }}) @{{}}\r\n\
             \"$($s0.VICTORY_UPLOAD_GUARD),$($s0.VICTORY_PLACED_COPIED),$($s0.VICTORY_THIN_UPLOAD_ORDER)|$($s1.VICTORY_UPLOAD_GUARD),$($s1.VICTORY_PLACED_COPIED),$($s1.VICTORY_THIN_UPLOAD_ORDER)|$($s2.VICTORY_UPLOAD_GUARD),$($s2.VICTORY_PLACED_COPIED),$($s2.VICTORY_THIN_UPLOAD_ORDER)\"",
            foxhound_functions()
        ));
        assert_eq!(got, ",,|,,|1,1,1");
    }

    /// Hybrid AMD iGPU + NVIDIA dGPU laptop (Ryzen 9 9955HX3D + RTX 5090 Laptop 24 GB):
    /// both Rust (`victory_hle::adapter::select_adapter`) and PowerShell (`Select-BestCard`)
    /// must atomically return RTX 5090 name + 24463 MB VRAM + NVIDIA driver, with DLSS and
    /// DLSS Frame Generation enabled and the 8 GB profile OFF.
    #[cfg(windows)]
    #[test]
    fn dual_gpu_ryzen_igpu_and_rtx_5090_selects_dgpu_atomically_in_rust_and_powershell() {
        use victory_hle::adapter::{AdapterCandidate, select_adapter};

        // 1. Rust atomic selection (even when AMD Radeon 610M has 2 GB BIOS UMA and the laptop display).
        let candidates = vec![
            AdapterCandidate {
                adapter: 0usize,
                name: "AMD Radeon(TM) 610M".to_owned(),
                dedicated_bytes: 2048 << 20,
                has_monitor: true,
                luid: Default::default(),
                high_perf_rank: 1,
            },
            AdapterCandidate {
                adapter: 1usize,
                name: "NVIDIA GeForce RTX 5090 Laptop GPU".to_owned(),
                dedicated_bytes: 24463 << 20,
                has_monitor: false,
                luid: Default::default(),
                high_perf_rank: 0,
            },
        ];
        let sel = select_adapter(candidates.clone(), None).expect("RTX 5090 selected");
        let own_mb = sel.dedicated_bytes >> 20;
        assert_eq!(sel.name, "NVIDIA GeForce RTX 5090 Laptop GPU");
        assert_eq!(own_mb, 24463);
        let mut o = options();
        o.framegen = Some(4);
        assert!(!card8_on(&o, Some(own_mb)), "24 GB RTX 5090 must not enable 8 GB profile");
        assert!(victory_hle::streamline::dlss_framegen_card(&sel.name));
        let (s, series_s) = settings_for(&o, &[], Some(Path::new(r"C:\nvidia")), &[], Some(&sel.name), false);
        assert!(!series_s);
        assert_eq!(s.get("VICTORY_DLSS").map(String::as_str), Some("1"));
        assert_eq!(s.get("VICTORY_DLSS_MODE").map(String::as_str), Some("quality"));
        assert_eq!(s.get("VICTORY_FRAMEGEN").map(String::as_str), Some("1"));
        assert_eq!(s.get("VICTORY_FRAMEGEN_X").map(String::as_str), Some("4"));

        // Explicit VICTORY_ADAPTER override still selects the iGPU atomically with its own VRAM.
        let igpu = select_adapter(candidates, Some("610M")).expect("override matched");
        assert_eq!(igpu.name, "AMD Radeon(TM) 610M");
        assert_eq!(igpu.dedicated_bytes >> 20, 2048);

        // 2. PowerShell atomic selection (`scripts/launch-checks.ps1`).
        let checks = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/launch-checks.ps1");
        let path = checks.to_string_lossy().replace('\'', "''");
        let got = powershell(&format!(
            ". '{path}'; \
             $c = @( \
               [pscustomobject]@{{ Name='AMD Radeon(TM) 610M'; DedicatedMB=[int64]2048; DriverVersion='32.0.21045.29003'; HasMonitor=$true }}, \
               [pscustomobject]@{{ Name='NVIDIA GeForce RTX 5090 Laptop GPU'; DedicatedMB=[int64]24463; DriverVersion='32.0.15.7283'; HasMonitor=$false }} \
             ); \
             $w = Select-BestCard $c '' 0; \
             \"$($w.Name)|$($w.DedicatedMB)|$($w.DriverVersion)|$(Test-CardWithoutDlss $w.Name)\""
        ));
        assert_eq!(got, "NVIDIA GeForce RTX 5090 Laptop GPU|24463|32.0.15.7283|False");
    }

    #[test]
    fn amd_fsr_card_detection_covers_rdna_2_3_35_4_and_excludes_nvidia_and_rdna1() {
        // RDNA 2 / 3 / 3.5 / 4 cards: supported for PC FidelityFX FSR upscaler + FSR 4 / FSR 3 FG.
        for card in [
            "AMD Radeon RX 6600",
            "AMD Radeon RX 6800 XT",
            "AMD Radeon RX 7600",
            "AMD Radeon RX 7900 XTX",
            "AMD Radeon RX 9060 XT",
            "AMD Radeon RX 9070 XT",
            "AMD Radeon(TM) 8060S Graphics",
            "AMD Radeon 890M Graphics",
        ] {
            assert!(amd_card(card), "expected amd_card({card})");
            assert!(amd_fsr4_card(card), "expected amd_fsr4_card({card})");
        }

        // Older AMD (RDNA 1 / Vega / Polaris): AMD card, but NOT in RDNA 2/3/3.5/4 auto-FSR4 list.
        for card in ["AMD Radeon RX 5700 XT", "AMD Radeon RX 580 Series", "Radeon RX Vega"] {
            assert!(amd_card(card), "expected amd_card({card})");
            assert!(!amd_fsr4_card(card), "unexpected amd_fsr4_card({card})");
        }

        // NVIDIA RTX 20 / 30 / 40 / 50 / GTX / Workstation & Intel Arc: NEVER AMD.
        for card in [
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 3080 Ti",
            "NVIDIA GeForce RTX 4070 SUPER",
            "NVIDIA GeForce RTX 4090",
            "NVIDIA GeForce RTX 5070 Ti",
            "NVIDIA GeForce RTX 5090",
            "NVIDIA RTX PRO 4000 Blackwell SFF Edition",
            "NVIDIA Quadro RTX 4000",
            "NVIDIA GeForce GTX 1080 Ti",
            "Intel(R) Arc(TM) A770 Graphics",
            "",
        ] {
            assert!(!amd_card(card), "unexpected amd_card({card})");
            assert!(!amd_fsr4_card(card), "unexpected amd_fsr4_card({card})");
        }
    }

    #[test]
    fn amd_fsr_powershell_card_detection_matches_rust() {
        let checks = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/launch-checks.ps1");
        let path = checks.to_string_lossy().replace('\'', "''");
        let got = powershell(&format!(
            ". '{path}'; \
             (@('AMD Radeon RX 6800 XT','AMD Radeon RX 7900 XTX','AMD Radeon(TM) 8060S Graphics','AMD Radeon 890M Graphics','AMD Radeon RX 9070 XT','AMD Radeon RX 5700 XT','NVIDIA GeForce RTX 5070 Ti','NVIDIA GeForce RTX 3080 Ti') | \
             ForEach-Object {{ \"$(Test-AmdCard $_):$(Test-AmdFsr4Card $_)\" }}) -join ','"
        ));
        assert_eq!(got, "True:True,True:True,True:True,True:True,True:True,True:False,False:False,False:False");
    }

    #[test]
    fn amd_fsr_auto_and_fsr_upgrade_to_fsr4_on_amd_and_never_on_nvidia() {
        // Darner `a48bcd4`: AUTO and FSR (from CLI or saved in victory-settings.txt)
        // both select `fsr4` on AMD RDNA 2/3/3.5/4 cards.
        for card in [
            "AMD Radeon RX 6800 XT",
            "AMD Radeon RX 7900 XTX",
            "AMD Radeon(TM) 8060S Graphics",
            "AMD Radeon 890M Graphics",
            "AMD Radeon RX 9070 XT",
        ] {
            for (cli_fg, saved_menu, expect_note) in [
                ("auto", "", false),
                ("auto", "VICTORY_MENU_FG_TYPE=auto\r\n", false),
                ("auto", "VICTORY_MENU_FG_TYPE=fsr\r\n", true),
                ("fsr", "", true),
            ] {
                let mut o = options();
                o.fg_type = cli_fg.to_owned();
                o.framegen = Some(4);
                let mut menu = parse_menu(saved_menu);
                let note = apply_amd_fsr4_choice(&mut o, &mut menu, Some(card));
                assert_eq!(note.is_some(), expect_note, "card={card} cli={cli_fg}");
                assert_eq!(o.fg_type, "fsr4", "card={card} cli={cli_fg}");
                if !saved_menu.is_empty() {
                    assert!(
                        menu.iter().any(|(k, v)| k == "VICTORY_MENU_FG_TYPE" && v == "fsr4"),
                        "saved auto/fsr menu entry must upgrade in place to fsr4"
                    );
                }
                let (s, series_s) = settings_for(&o, &menu, None, &[], Some(card), false);
                let get = |k: &str| s.get(k).map(String::as_str);
                assert!(!series_s, "AMD PC FSR keeps Series X 1440p profile on {card}");
                assert_eq!(get("VICTORY_PC_FSR"), Some("1"), "{card}");
                assert_eq!(get("VICTORY_FSR_FRAMEGEN"), Some("4"), "{card}");
                assert_eq!(get("VICTORY_FRAMEGEN_X"), Some("2"), "FSR FG capped at 2x on {card}");
                assert_eq!(get("VICTORY_DLSS_MODE"), Some("quality"), "{card}");
                assert_eq!(get("VICTORY_TEXTURE_ROOM_PERCENT"), Some("80"), "{card}");
                assert_eq!(get("VICTORY_DLSS"), None, "no DLSS on {card}");
                assert_eq!(get("VICTORY_FRAMEGEN"), None, "no DLSS-G on {card}");
                assert_eq!(get("VICTORY_VFG_X"), None, "no VFG on {card}");
            }

            // Upscaler-only mode (framegen off, dlss quality): PC FSR upscaler active, FG off.
            let mut o = options();
            let mut menu = Vec::new();
            apply_amd_fsr4_choice(&mut o, &mut menu, Some(card));
            let (s, series_s) = settings_for(&o, &menu, None, &[], Some(card), false);
            assert!(!series_s);
            assert_eq!(s.get("VICTORY_PC_FSR").map(String::as_str), Some("1"));
            assert_eq!(s.get("VICTORY_FSR_FRAMEGEN"), None);
            assert_eq!(s.get("VICTORY_DLSS"), None);

            // With `fsr4` active and `--dlss off`, PC FSR falls back to `quality` scale (matches Darner).
            let mut o = options();
            o.dlss = "off".to_owned();
            o.framegen = Some(2);
            let mut menu = Vec::new();
            apply_amd_fsr4_choice(&mut o, &mut menu, Some(card));
            let (s, _) = settings_for(&o, &menu, None, &[], Some(card), false);
            assert_eq!(s.get("VICTORY_PC_FSR").map(String::as_str), Some("1"));
            assert_eq!(s.get("VICTORY_DLSS_MODE").map(String::as_str), Some("quality"));
            assert_eq!(s.get("VICTORY_FSR_FRAMEGEN").map(String::as_str), Some("4"));
        }

        // Older AMD RDNA 1 (RX 5700 XT) does NOT auto-select fsr4.
        let mut o = options();
        let mut menu = Vec::new();
        apply_amd_fsr4_choice(&mut o, &mut menu, Some("AMD Radeon RX 5700 XT"));
        assert_eq!(o.fg_type, "auto");

        // NVIDIA RTX 20 / 30 / 40 / 50: NEVER touched by `apply_amd_fsr4_choice`, NEVER gets VICTORY_PC_FSR!
        for card in [
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 3080 Ti",
            "NVIDIA GeForce RTX 4070",
            "NVIDIA GeForce RTX 5070 Ti",
            "NVIDIA GeForce RTX 5090",
        ] {
            let mut o = options();
            o.framegen = Some(2);
            let mut menu = parse_menu("VICTORY_MENU_FG_TYPE=auto\r\n");
            let note = apply_amd_fsr4_choice(&mut o, &mut menu, Some(card));
            assert!(note.is_none());
            assert_eq!(o.fg_type, "auto", "NVIDIA card {card} must stay auto");
            assert!(menu.iter().any(|(k, v)| k == "VICTORY_MENU_FG_TYPE" && v == "auto"));
            let (s, _) = settings_for(&o, &menu, Some(Path::new(r"C:\nvidia")), &[], Some(card), false);
            assert_eq!(s.get("VICTORY_PC_FSR"), None, "NVIDIA {card} must never set VICTORY_PC_FSR");
            assert_eq!(s.get("VICTORY_DLSS").map(String::as_str), Some("1"), "NVIDIA {card} keeps DLSS");
            if victory_hle::streamline::dlss_framegen_card(card) {
                assert_eq!(s.get("VICTORY_FRAMEGEN").map(String::as_str), Some("1"), "RTX 40/50 keeps DLSS-G");
                // `auto` leaves analytical FSR 3 ("1", never "4") as dormant fallback; DLSS-G takes precedence.
                assert_eq!(s.get("VICTORY_FSR_FRAMEGEN").map(String::as_str), Some("1"));
            } else {
                assert_eq!(s.get("VICTORY_FSR_FRAMEGEN").map(String::as_str), Some("1"), "RTX 20/30 keeps FSR 3 (not 4)");
            }
        }
    }

    #[test]
    fn amd_fsr_glass_prepass_left_out_on_amd_only_and_opt_in_keeps_it() {
        // Darner `8796899`: AMD skips breakable-glass alpha prepass `cad3ecfdcdcf2a7d` unless opted in.
        assert_eq!(with_left_out("", AMD_GLASS_PREPASS), AMD_GLASS_PREPASS);
        assert_eq!(with_left_out("deadbeef", AMD_GLASS_PREPASS), format!("deadbeef,{AMD_GLASS_PREPASS}"));
        assert_eq!(with_left_out("CAD3ECFDCDCF2A7D", AMD_GLASS_PREPASS), "CAD3ECFDCDCF2A7D");

        for card in ["AMD Radeon RX 9070 XT", "AMD Radeon RX 7900 XTX", "AMD Radeon RX 5700 XT"] {
            let mut s = BTreeMap::new();
            apply_amd_glass_prepass(&mut s, Some(card), false);
            assert_eq!(s.get("VICTORY_LEAVE_OUT").map(String::as_str), Some(AMD_GLASS_PREPASS), "{card}");

            // Preserves any existing left-out hashes without duplicating.
            let mut s = BTreeMap::from([("VICTORY_LEAVE_OUT".to_owned(), "1111222233334444".to_owned())]);
            apply_amd_glass_prepass(&mut s, Some(card), false);
            assert_eq!(
                s.get("VICTORY_LEAVE_OUT").map(String::as_str),
                Some("1111222233334444,cad3ecfdcdcf2a7d"),
                "{card}"
            );

            // Opt-in via VICTORY_AMD_GLASS_PREPASS=1 (either in settings or inherited env) keeps it.
            let mut s = BTreeMap::from([("VICTORY_AMD_GLASS_PREPASS".to_owned(), "1".to_owned())]);
            apply_amd_glass_prepass(&mut s, Some(card), false);
            assert_eq!(s.get("VICTORY_LEAVE_OUT"), None, "opt-in via settings on {card}");

            let mut s = BTreeMap::new();
            apply_amd_glass_prepass(&mut s, Some(card), true);
            assert_eq!(s.get("VICTORY_LEAVE_OUT"), None, "opt-in via env on {card}");
        }

        // NVIDIA cards NEVER get breakable-glass prepass skipped.
        for card in [
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 3080 Ti",
            "NVIDIA GeForce RTX 4090",
            "NVIDIA GeForce RTX 5070 Ti",
        ] {
            let mut s = BTreeMap::new();
            apply_amd_glass_prepass(&mut s, Some(card), false);
            assert_eq!(s.get("VICTORY_LEAVE_OUT"), None, "NVIDIA {card} must not skip glass prepass");
        }
    }

    #[test]
    fn amd_fsr_get_fsr_script_and_three_dll_check() {
        // `scripts/get-amd-fsr.ps1` downloads all 3 official AMD FidelityFX DLLs (~85 MB) with pinned SHA-256s.
        assert!(FETCH_FSR.contains(FSR_FILES[0]));
        assert!(FETCH_FSR.contains(FSR_FILES[1]));
        assert!(FETCH_FSR.contains(FSR_UPSCALER_FILE));
        assert!(FETCH_FSR.contains("AAD4FCCCCB29084A655F9A4F9F613BD22C8C03FB4A0F8840148CC6543B4CCACE"));
        assert!(FETCH_FSR.contains("85 MB"));

        // 2-DLL folder satisfies NVIDIA FSR 3 FG (`has_fsr`) but NOT AMD PC FSR (`has_pc_fsr`).
        let dir = std::env::temp_dir().join(format!("victory-amd-fsr-dlls-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(FSR_FILES[0]), b"").unwrap();
        std::fs::write(dir.join(FSR_FILES[1]), b"").unwrap();
        assert!(has_fsr(&dir));
        assert!(!has_pc_fsr(&dir));
        std::fs::write(dir.join(FSR_UPSCALER_FILE), b"").unwrap();
        assert!(has_pc_fsr(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn amd_fsr_pc_fsr_clears_stale_nvidia_vfg_and_dlss_settings_from_menu() {
        let mut o = options();
        o.framegen = Some(2);
        let mut menu = parse_menu(
            "VICTORY_MENU_FG_TYPE=auto\r\nVICTORY_DLSS=1\r\nVICTORY_FRAMEGEN=1\r\nVICTORY_VFG_X=2\r\n",
        );
        apply_amd_fsr4_choice(&mut o, &mut menu, Some("AMD Radeon RX 9070 XT"));
        assert_eq!(o.fg_type, "fsr4");
        let (s, series_s) = settings_for(&o, &menu, None, &[], Some("AMD Radeon RX 9070 XT"), false);
        assert!(!series_s);
        assert_eq!(s.get("VICTORY_PC_FSR").map(String::as_str), Some("1"));
        assert_eq!(s.get("VICTORY_FSR_FRAMEGEN").map(String::as_str), Some("4"));
        assert_eq!(s.get("VICTORY_DLSS"), None, "stale VICTORY_DLSS must be cleared on pc_fsr");
        assert_eq!(s.get("VICTORY_FRAMEGEN"), None, "stale VICTORY_FRAMEGEN must be cleared on pc_fsr");
        assert_eq!(s.get("VICTORY_VFG_X"), None, "stale VICTORY_VFG_X must not disable AMD FSR 4 FG");

        // Explicit --set override still wins over the stale-menu strip.
        o.more.push("VICTORY_VFG_X=2".to_owned());
        let (s, _) = settings_for(&o, &menu, None, &[], Some("AMD Radeon RX 9070 XT"), false);
        assert_eq!(s.get("VICTORY_VFG_X").map(String::as_str), Some("2"));

        // PowerShell parity checks: play-foxhound.ps1 and play-gta6-framegen.ps1.
        let foxhound = include_str!("../../../scripts/play-foxhound.ps1");
        assert!(foxhound.contains("if ($amdCard -and -not $env:VICTORY_AMD_SIZE_HANDLE)"));
        assert!(foxhound.contains("$fgAsked = $false"));
        assert!(foxhound.contains("$settings.Remove('VICTORY_VFG_X')"));
        let fg_script = include_str!("../../../scripts/play-gta6-framegen.ps1");
        assert!(fg_script.contains("$menuFgType -in 'fsr', 'fsr4'"));
    }
}
