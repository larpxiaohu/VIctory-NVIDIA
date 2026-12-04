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

/// The two AMD files FSR 3 frame generation loads.
const FSR_FILES: [&str; 2] = ["amd_fidelityfx_loader_dx12.dll", "amd_fidelityfx_framegeneration_dx12.dll"];

/// The settings the title is started with (`scripts\play-foxhound.ps1` has
/// the same, with what each is for).
const SETTINGS: &[(&str, &str)] = &[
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
    // Light without the title's ray tracing
    ("VICTORY_AMBIENT", "0.8"),
    ("VICTORY_AMBIENT_AIR", "1.5"),
    ("VICTORY_AMBIENT_SPECULAR", "1"),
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
    ("VICTORY_LAND_TITLE_WINS", "1"),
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
];

/// A card with less of its own (dedicated) memory than this, in MB, gets the
/// 8 GB profile (`CARD8`). `$card8BelowMB` in scripts\launch-checks.ps1.
const CARD8_BELOW_MB: u64 = 10_000;
/// The 8 GB profile: switches that go over `SETTINGS` on a card with less than
/// `CARD8_BELOW_MB` of its own memory, or with `--card-8gb`. What the menu
/// saved and `--set` still go over these. The same table is `$card8` in
/// scripts\play-foxhound.ps1 (a test below reads it).
const CARD8: &[(&str, &str)] = &[
    // v1.9.5, the low spec mode: textures get 80 % of the card's budget (v1.9's value before
    // 30 Nov: about 1 GB less texture memory, a little softer), and the layer's memory windows
    // stay in system memory instead of card memory (about 1 GB). Not yet measured on an 8 GB card.
    ("VICTORY_TEXTURE_ROOM_PERCENT", "80"),
    ("VICTORY_WINDOWS_BAR_MB", "0"),
];

/// Whether this start takes the 8 GB profile: `--no-card-8gb` never (and over
/// `--card-8gb`), `--card-8gb` always, else on a card with less than
/// `CARD8_BELOW_MB` of its own memory; memory not read (`None`): not.
fn card8_on(o: &Play, card_mb: Option<u64>) -> bool {
    !o.no_card_8gb && (o.card_8gb || card_mb.is_some_and(|mb| mb < CARD8_BELOW_MB))
}

/// The own memory, in MB, of the card the game takes (`hardware_adapter`, as
/// the host device does): None with no hardware adapter or none reported.
fn card_own_mb() -> Option<u64> {
    victory_shader::emit::host::hardware_adapter().map(|(_, _, own)| own >> 20).filter(|mb| *mb > 0)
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
const KEPT: &[&str] = &[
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
    // Set (to the old process's GetTickCount) only by the F1 menu's restart (crates\victory-gpu\src\host\menu.rs), carried to
    // the game; PLAY_FRAMEGEN.cmd clears it for an ordinary start.
    "VICTORY_MENU_RESTART",
];

const FG_TYPES: [&str; 4] = ["auto", "dlss", "fsr", "vfg"];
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
    /// Which frame generation: auto (DLSS frame generation where the card has
    /// it, RTX 40 and later, else AMD FSR 3), dlss, fsr (2X at most), or vfg
    /// (optional NVIDIA Video Effects, 2X-6X on RTX + CUDA 12). FSR 3 needs
    /// AMD's FidelityFX DLLs (`VICTORY_FIDELITYFX_DIR`, else a `fidelityfx`
    /// folder beside this program) and, on Series X, DLSS.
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
const PICTURE_FIXES: [&str; 5] = [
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
fn home() -> Result<PathBuf> {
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

/// The folder with NVIDIA's files: the one `VICTORY_STREAMLINE_DIR` names,
/// where `get-dlss` puts them, or beside this program (a repository's
/// `nvidia-sdk`, or the files themselves).
fn streamline_dir(here: &Path) -> Option<PathBuf> {
    let named = std::env::var_os("VICTORY_STREAMLINE_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let ours = nvidia_home().ok().map(|d| d.join("Streamline").join("bin").join("x64"));
    let beside = [here.join("nvidia-sdk").join("Streamline").join("bin").join("x64"), here.to_path_buf()];
    named.into_iter().chain(ours).chain(beside).find(|d| has_streamline(d))
}

/// Where `victory get-fsr` puts AMD's files.
fn amd_home() -> Result<PathBuf> {
    Ok(home()?.join("amd-fidelityfx"))
}

fn has_fsr(dir: &Path) -> bool {
    FSR_FILES.iter().all(|f| dir.join(f).is_file())
}

/// The folder with AMD's FSR 3 files: the one `VICTORY_FIDELITYFX_DIR` names,
/// where `get-fsr` puts them, or beside this program (a `fidelityfx` folder,
/// a repository's `amd-sdk`, or the files themselves).
fn fidelityfx_dir(here: &Path) -> Option<PathBuf> {
    let named = std::env::var_os("VICTORY_FIDELITYFX_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let ours = amd_home().ok();
    let beside = [here.join("fidelityfx"), here.join("amd-sdk").join("FidelityFX").join("bin"), here.to_path_buf()];
    named.into_iter().chain(ours).chain(beside).find(|d| has_fsr(d))
}

/// The lines `NAME=value` of the menu's file (a leading byte-order mark, from a file saved by
/// hand, left out: with it the first line's name was refused).
fn parse_menu(text: &str) -> Vec<(String, String)> {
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
/// workstation cards) where DLSS Frame Generation is unavailable and NVIDIA VFG
/// is the recommended `auto` choice when its official runtime files are present.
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
fn settings(
    o: &Play,
    menu: &[(String, String)],
    streamline: Option<&Path>,
    card8: &[(&str, &str)],
) -> (BTreeMap<String, String>, bool) {
    settings_for(o, menu, streamline, card8, None, false)
}

fn settings_for(
    o: &Play,
    menu: &[(String, String)],
    streamline: Option<&Path>,
    card8: &[(&str, &str)],
    adapter_name: Option<&str>,
    has_vfg_files: bool,
) -> (BTreeMap<String, String>, bool) {
    let saved = |k: &str| menu.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    let series_s = saved("VICTORY_MENU_CONSOLE").map_or(o.series_s, |c| c == "series-s");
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
    let (mut framegen, mut times) = (o.framegen.is_some(), o.framegen.unwrap_or(2));
    if let Some(saved) = saved("VICTORY_MENU_FRAMEGEN") {
        let n = saved.parse::<u32>().ok().filter(|n| (1..=6).contains(n));
        framegen = n.is_some();
        if let Some(n) = n.filter(|n| *n >= 2) {
            times = n;
        }
    }
    let fg_type = saved("VICTORY_MENU_FG_TYPE").filter(|t| FG_TYPES.contains(t)).unwrap_or(&o.fg_type);
    let fg_asked = framegen || (o.framegen_ready && !o.no_framegen_ready);
    // On RTX 20/30 cards, `auto` recommends NVIDIA VFG when its official runtime files are present;
    // otherwise it falls back to FSR 3 exactly as before. RTX 40/50 and non-NVIDIA are unchanged.
    let auto_vfg =
        fg_type == "auto" && fg_asked && has_vfg_files && adapter_name.is_some_and(vfg_auto_card);
    let use_vfg = fg_type == "vfg" || auto_vfg;
    // AMD FidelityFX FSR 3 frame generation generates at most one frame per rendered frame (2X max).
    // Cap before choosing VICTORY_TEXTURE_ROOM_PERCENT so FSR never gets the tighter 3X-6X DLSS budget.
    if fg_type == "fsr" && framegen && times > 2 {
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
    if dlss != "off"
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
            } else if o.framegen_ready && !o.no_framegen_ready {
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
    if dlss_on && !use_vfg && matches!(fg_type, "auto" | "fsr") && fg_asked {
        set("VICTORY_FSR_FRAMEGEN", "1");
        if fg_type == "fsr" {
            s.remove("VICTORY_FRAMEGEN");
        }
        let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
        let x = *framegen_x.get_or_insert(if framegen { times } else { 0 });
        set("VICTORY_FRAMEGEN_X", &x.to_string());
        if !s.contains_key("VICTORY_TEXTURE_ROOM_PERCENT") {
            s.insert("VICTORY_TEXTURE_ROOM_PERCENT".to_owned(), if framegen { "80" } else { "86" }.to_owned());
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
    for &(k, v) in card8 {
        set(k, v);
    }
    for (k, v) in menu.iter().filter(|(k, _)| !k.starts_with("VICTORY_MENU_")) {
        if v.is_empty() {
            s.remove(k);
        } else {
            s.insert(k.clone(), v.clone());
        }
    }
    for (k, v) in o.more.iter().filter_map(|m| m.split_once('=')) {
        s.insert(k.trim().to_owned(), v.trim().to_owned());
    }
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
    set("VICTORY_MENU_S_RES", if dlss_on { s_res } else { "720" });
    set("VICTORY_MENU_DLSS", if dlss_on { dlss } else { "off" });
    set("VICTORY_MENU_FRAMEGEN", &framegen_x.unwrap_or(0).to_string());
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

/// Runs the AMD fetcher: AMD's FSR 3 files from AMD's GitHub into `to`.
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
        status.success() && has_fsr(to),
        "AMD's files did not arrive (see above); the title runs without FSR 3 frame generation"
    );
    Ok(())
}

/// `victory get-fsr`.
pub(crate) fn get_fsr() -> Result<()> {
    let to = amd_home()?;
    let _ = std::fs::remove_file(to.join("declined"));
    fetch_fsr(&to)
}

/// Asks once, at a start that would use FSR 3 without AMD's files, whether to fetch them.
fn offer_fsr(card: &str) {
    let Ok(to) = amd_home() else { return };
    let declined = to.join("declined");
    if declined.exists() || !std::io::stdin().is_terminal() {
        println!("No AMD FSR 3 files: frame generation stays off on this card (`victory get-fsr` fetches them).");
        return;
    }
    if card.is_empty() {
        println!("FSR 3 frame generation is chosen, and AMD's files for it are not on this PC yet.");
    } else {
        println!("This card ({card}) has no DLSS frame generation (it needs an RTX 40 or later), but AMD's");
        println!("FSR 3 frame generation runs on it (2x). AMD's files for it are not on this PC yet.");
    }
    println!("They are AMD's own, under AMD's licence, and come from github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK");
    println!("(about 30 MB, once).");
    print!("Download them now? [Y/n] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    if answer.trim().to_ascii_lowercase().starts_with('n') {
        let _ = std::fs::create_dir_all(&to);
        let _ = std::fs::write(&declined, "asked once; `victory get-fsr` fetches them\r\n");
        println!("Not downloaded. `victory get-fsr` does it later; the title runs without frame generation.");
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

/// Loads MFG Unlocker (`VICTORY_MFG_UNLOCKER_DLL`, set by [`prepare`] with the option on) into
/// this process, before the layer makes its device or loads Streamline: it wraps NVIDIA's frame
/// generation from there, as it would loaded by Windows in place of `winmm.dll`. It writes its
/// own logs and settings (`RTXMFG-...`) beside the program; Backspace opens its menu.
pub(crate) fn load_mfg() {
    let Some(dll) = std::env::var_os("VICTORY_MFG_UNLOCKER_DLL").filter(|v| !v.is_empty()).map(PathBuf::from) else {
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
    let menu = parse_menu(&std::fs::read_to_string(&menu_file).unwrap_or_default());
    check_shader_model(named_adapter(o, &menu).as_deref())?;
    std::fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
    let picked = menu.iter().rev().find(|(k, _)| k == "VICTORY_MENU_DLSS").map(|(_, v)| v.as_str());
    if picked.unwrap_or(o.dlss.as_str()) != "off" && streamline_dir(&here).is_none() {
        offer_dlss(picked.is_some_and(|d| DLSS_MODES.contains(&d)));
    }
    let streamline = streamline_dir(&here);
    // The 8 GB profile, from the own memory of the card the game will take: a card named
    // by --set or the menu is put in this process's environment first (the game gets the
    // same value from the settings below).
    if !o.no_card_8gb
        && let Some(name) = named_adapter(o, &menu)
    {
        // SAFETY: as below, before any thread of ours is started.
        unsafe { std::env::set_var("VICTORY_ADAPTER", name) };
    }
    let card_mb = if o.no_card_8gb { None } else { card_own_mb() };
    let card8 = card8_on(o, card_mb);
    let card_name = victory_hle::streamline::adapter_name();
    let vfg_found = vfg_dir(&here);
    let (mut s, series_s) = settings_for(
        o,
        &menu,
        streamline.as_deref(),
        if card8 { CARD8 } else { &[] },
        card_name.as_deref(),
        vfg_found.is_some(),
    );
    if let Some(line) = card8_line(o, card_mb, CARD8.is_empty()) {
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
    // FSR 3 made ready: AMD's files, asked for only where they would be used (FSR 3 chosen,
    // or a card without DLSS Frame Generation).
    if s.contains_key("VICTORY_FSR_FRAMEGEN") {
        if fidelityfx_dir(&here).is_none() {
            let chosen = s.get("VICTORY_MENU_FG_TYPE").is_some_and(|t| t == "fsr");
            let card = victory_hle::streamline::adapter_name().unwrap_or_default();
            if chosen || !victory_hle::streamline::dlss_framegen_card(&card) {
                offer_fsr(if chosen { "" } else { &card });
            }
        }
        if let Some(dir) = fidelityfx_dir(&here) {
            s.insert("VICTORY_FIDELITYFX_DIR".to_owned(), dir.to_string_lossy().into_owned());
        }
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
        && let Some(card) = victory_hle::streamline::adapter_name().filter(|c| older_rtx(c))
        && offer_mfg(&card, &menu_file)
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
        assert!(SETTINGS.iter().chain(CARD8).all(|(k, _)| *k != "VICTORY_LAST_FILE"));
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
        assert_eq!((get("VICTORY_LAND_TITLE_WINS"), get("VICTORY_LAND_CLASH")), (Some("1"), None));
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
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("1000"));
        assert_eq!((get("VICTORY_MENU_DLSS"), get("VICTORY_MENU_FRAMEGEN")), (Some("quality"), Some("0")));
        assert_eq!((get("VICTORY_MENU_CONSOLE"), get("VICTORY_MENU_FPS")), (Some("series-x"), Some("1000")));
        o.framegen = Some(2);
        let (s, _) = settings(&o, &[], Some(dir), &[]);
        assert_eq!(s.get("VICTORY_TEXTURE_ROOM_PERCENT").map(String::as_str), Some("90"));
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
    fn auto_fg_type_picks_vfg_on_rtx_20_30_only_when_files_present() {
        let mut o = options();
        o.framegen = Some(2);

        // RTX 20 / 30 with official VFG files present: auto picks VFG (Medium, 2x), no DLSS-G/FSR.
        for card in [
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 2080 Ti",
            "NVIDIA GeForce RTX 3060",
            "NVIDIA GeForce RTX 3080 Ti",
            "NVIDIA Quadro RTX 4000",
            "NVIDIA RTX A4000",
            "NVIDIA TITAN RTX",
        ] {
            let (s, _) = settings_for(&o, &[], Some(Path::new("x")), &[], Some(card), true);
            let get = |k: &str| s.get(k).map(String::as_str);
            assert_eq!(get("VICTORY_VFG_X"), Some("2"), "card {card}");
            assert_eq!(get("VICTORY_VFG_QUALITY"), Some("1"), "card {card}");
            assert_eq!(get("VICTORY_MENU_FG_TYPE"), Some("auto"), "card {card}");
            assert_eq!(get("VICTORY_DLSS"), Some("1"), "card {card}");
            assert_eq!(get("VICTORY_FRAMEGEN"), None, "card {card}");
            assert_eq!(get("VICTORY_FSR_FRAMEGEN"), None, "card {card}");

            // Missing VFG files on RTX 20/30: exact same FSR fallback as today.
            let (s, _) = settings_for(&o, &[], Some(Path::new("x")), &[], Some(card), false);
            let get = |k: &str| s.get(k).map(String::as_str);
            assert_eq!(get("VICTORY_VFG_X"), None, "fallback {card}");
            assert_eq!(get("VICTORY_FSR_FRAMEGEN"), Some("1"), "fallback {card}");
            assert_eq!(get("VICTORY_FRAMEGEN_X"), Some("2"), "fallback {card}");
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
        assert!(launcher.contains("choice /c 1234567RQ ") && launcher.contains("if errorlevel 8 goto :report"));
        let alone = include_str!("../../../REPORT.cmd");
        assert!(alone.contains("scripts\\report.ps1") && alone.contains("extract the WHOLE zip first"));
        assert!(alone.trim_end().ends_with("pause"));
        let ps = include_str!("../../../scripts/play-foxhound.ps1");
        assert!(ps.contains("double-click REPORT.cmd (or PLAY_FRAMEGEN.cmd report)'"));
    }
}
