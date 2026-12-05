# Xiaohu

> **Xiaohu (v2.3)** is a compatibility-layer launcher and runtime tuned for
> **NVIDIA RTX** and **AMD Radeon (RDNA 2/3/3.5/4)** GPUs (forked from
> [VIctory](https://github.com/Marvisak/VIctory) /
> [foxhound](https://github.com/readmet3xt-lab/foxhound), with ports from
> Darner and upstream contributors, all **GPL-3.0-or-later**).
> Existing `%LOCALAPPDATA%\victory` saves and settings, `victory.exe`,
> `victory-settings.txt`, `VICTORY_*` environment switches, and a
> `VIctory-Launcher.cmd` forwarding shim are preserved so existing users keep
> all saves and settings 100% intact. Because v2.3 includes updated DXR 1.1 and
> shader optimizations, v2.2 upgraders take one clean shader-cache update via
> the 1-click **Preload Shaders** button in `Xiaohu-Launcher.cmd`.

> **Reporting a problem?** Double-click **`REPORT.cmd`** (or open the **Report**
> tab in **`Xiaohu-Launcher.cmd`** and click **Copy**). It generates a compact,
> **privacy-safe** summary (`victory-report.txt`, also copied to your clipboard)
> with **no usernames, computer names, or folder paths** -- covering your GPU,
> driver, RAM/pagefile, shader-cache key, 10-second frame-pacing health
> (`p95`/`p99`, `>33 ms`/`>50 ms`/`>100 ms` hitches, CPU steal, page faults),
> top hitch causes, Frame Gen / Reflex state, and symbolic D3D12 TDR/DRED crash
> verdicts.
>
> For deep crash debugging, also attach **both** logs from the run that went
> wrong (paste `%LOCALAPPDATA%` into File Explorer's address bar):
>
> 1. **The play log**, in `%LOCALAPPDATA%\victory\logs\`: the newest
>    `victory-nvidia-play-<date>-<time>-<number>.log` (from `victory.exe`) or
>    `victory-nvidia-<date>-<time>.log` (from the script launcher). The window
>    shows its path at the start, on the line `Log: ...`.
> 2. **The crash log**: `%LOCALAPPDATA%\VIctory\data\7952987A\crashes.log`, and,
>    if there is one from that run, the newest `victory-<date>-<time>-<number>.crash.log`
>    in `%LOCALAPPDATA%\VIctory\data\7952987A\temp\`.
>
> Also say which GPU, RAM size, Windows version (10 or 11), and release you used.
>
> **Labels.** Please label your issue or pull request so it reaches the right
> list. If GitHub doesn't let you set labels, put the label in your title instead,
> for example `[crash] Stops after the first cutscene`: a bot turns the
> tags into labels and takes them out of the title.
>
> - **What it is:** `bug`, `crash`, `performance`, `enhancement`, `question`,
>   `documentation` or `report` (a test report or results, nothing to fix).
> - **Where it shows:** `rendering`, `lighting`, `shaders`, `dlss`,
>   `frame-generation`, `memory`, `startup`, `audio`, `input` or `cutscene`.
> - **Your setup:** `NVIDIA`, `AMD` or `INTEL`, plus `RAYTRACING` if ray tracing
>   was on, `series-s` for the Series S profile and `linux-proton` on Linux.
>
> **Opening a pull request?** Label it with what it does: `pr-fix`,
> `pr-feature`, `pr-performance`, `pr-diagnostics`, `pr-refactor`, `pr-docs` or
> `pr-tests`. Add the area labels above too, and link the issue it fixes
> (`Fixes #123`). Say how you tested it: your GPU, and what you saw before and
> after.
>
> **Before you start on a fix,** search the open pull requests (and #1138) for
> the issue number and the files you plan to change, and comment `/claim` on the
> issue so others know you're on it. Opening a draft pull request early works too.

## Upscaling & frame generation: what your card supports

| Your card | Upscaler | Frame generation | Notes & limits |
| --- | --- | --- | --- |
| **NVIDIA GeForce RTX 40 & RTX 50** | **NVIDIA DLSS** | **DLSS Frame Generation + Reflex Low Latency & Boost** | 2x on RTX 40; up to 6x multi-frame gen on RTX 50; Reflex Low Latency + Boost (`VICTORY_REFLEX_BOOST=1`). Run `Get-NVIDIA-DLSS.cmd` once (~70 MB). |
| **NVIDIA GeForce RTX 20 & RTX 30** | **NVIDIA DLSS** | **AMD FSR 3 FG (2x) + native NVIDIA Reflex & PCL**, optional **NVIDIA VFG** (`Get-NVIDIA-VFG.cmd`, ~210 MB), or third-party [MFG Unlocker](https://github.com/dashdogy/MFG-Unlocker) (see [below](#mfg-unlocker)) | `AUTO` uses native AMD FSR 3 FG (2x max) alongside NVIDIA Reflex + PCL (`VICTORY_REFLEX_BOOST=1` supported). DLSS upscaling works on both Series X and Series S. |
| **AMD Radeon RDNA 4** (RX 9060 XT / 9070 / 9070 XT) | **AMD PC FidelityFX FSR 4** (FP8, automatic) | **FSR 4 ML Frame Generation** (2x max, SDR & HDR10) | Run **`Get-AMD-FSR.cmd`** once (~85 MB, 3 signed FidelityFX SDK v2.4.0 DLLs). Works in **Series X 1440p and Series S** with no DLSS required; `AUTO` / `FSR` selects `fsr4` automatically. |
| **AMD Radeon RDNA 2 / 3 / 3.5** (RX 6000 / 7000, Radeon 8060S / 890M) | **AMD PC FidelityFX FSR 3.1 / FSR 4** (INT8 where supported, automatic) | **FSR 3 Frame Generation** (2x max, SDR & HDR10, fed by PC FidelityFX depth/MV snapshots) | Run **`Get-AMD-FSR.cmd`** once (~85 MB). Works in **Series X 1440p and Series S**; automatic AMD breakable-glass prepass fix (`cad3ecfdcdcf2a7d`) and `VICTORY_AMD_SIZE_HANDLE=1`. |
| **Other DX12 SM 6.6 cards** (AMD RDNA 1, Intel Arc, GeForce GTX) | Title upscaler (Series S fallback) | Off by default (FSR 3 FG 2x optional where supported) | Series S profile recommended. On dual-GPU laptops (e.g., AMD Ryzen iGPU + NVIDIA RTX dGPU), Xiaohu automatically selects the high-performance discrete GPU. |

- **At every start the game tells you** which upscaler and frame generator your
  card runs (and why not if it cannot) at the top of the picture for the first
  30 seconds and in the console window.
- **F1 menu, FRAME GEN TYPE**: `AUTO` (DLSS on RTX 40/50, FSR 4/3 on AMD RDNA
  2/3/3.5/4, FSR 3 or VFG on RTX 20/30), `DLSS`, `FSR 3`, or `VFG`.
  **FRAME GENERATION** switches it off or on.
- **AMD FidelityFX SDK setup (`Get-AMD-FSR.cmd`):** PC FSR 3.1/4 upscaling and
  FSR 3/4 frame generation use AMD's three official signed FidelityFX SDK v2.4.0
  DLLs (`amd_fidelityfx_loader_dx12.dll`,
  `amd_fidelityfx_framegeneration_dx12.dll`, and
  `amd_fidelityfx_upscaler_dx12.dll`, about 85 MB total). They are AMD's files
  and are not bundled in this repository. Double-click **`Get-AMD-FSR.cmd`**
  (or run `victory.exe get-fsr`, or let the first start fetch them automatically
  from AMD's official `GPUOpen-LibrariesAndSDKs/FidelityFX-SDK` GitHub). Every
  file is verified against its tested SHA-256 and loaded only with AMD's valid
  signature. A `fidelityfx` folder beside `victory.exe`, `amd-sdk\FidelityFX\bin`,
  or `VICTORY_FIDELITYFX_DIR` all work.

## Quick start: Xiaohu v2.3

### 1. Recommended: `Xiaohu-Launcher.cmd` (GUI Launcher)

Extract the release zip into its own clean folder (do not overwrite an older
install), then double-click **`Xiaohu-Launcher.cmd`** (`VIctory-Launcher.cmd`
is kept as a silent backwards-compatible forwarding shim). Nothing to install:
it uses Windows' built-in PowerShell and WPF.

- **Play (Mode 3 recommended across all PCs):** Pick a preset card and click
  **PLAY**. **Mode 3 (`Series S + DLSS/FSR Quality + frame gen`) is preselected
  and recommended across all PCs** as the best all-around smoothness and FPS
  sweet spot. Mode 1 (Series X 1440p), Mode 7 (8 GB VRAM low-spec), and Mode 16
  (`PLAY_16GB.cmd` for 16 GB RAM PCs) are all one click away. Your last choice
  is remembered in `launcher.ini`.
- **1-Click Preload Shaders & isolated RT-ON / RT-OFF caches:** The **Shader
  Cache Status** card sits right at the top of the **Play** tab (with a live
  status strip on **Settings**). Backed by deterministic `victory.exe shader-key`
  and multi-profile `<cache_dir>\pipelines\preloaded-keys.txt`, it shows whether
  your shader cache is `UpToDate`, `LegacyWarm`, `NotPreloaded`, or `Changed`.
  **Upgrading from v2.2:** all saves and settings in `%LOCALAPPDATA%\victory`
  stay 100% intact; v2.3 takes one clean shader-cache update for DXR 1.1 and
  shader optimizations -- click **Preload Shaders** once on first launch
  (~5-10 min, or run `PLAY_FRAMEGEN.cmd preload`) to precompile pipelines
  cleanly without launching the game. After that, toggling RT-ON / RT-OFF keeps
  completely separate `host-pipelines.bin` (RT-OFF) and `host-pipelines-rt.bin`
  (RT-ON) caches so switching modes never invalidates the other cache.
- **This PC:** Checks your discrete GPU & VRAM (handling dual-GPU laptops cleanly),
  physical RAM & total commit headroom, Hardware-Accelerated GPU Scheduling,
  CPU AVX2 / x86-64-v3 support (`scripts/cpu-check.ps1`), game dump folder
  (`game_dir.txt`), and whether NVIDIA DLSS / AMD FSR / `victory.exe` are ready.
- **Settings & Mouse/Keyboard out-of-the-box:** Safe editor for
  `victory-settings.txt` (always saved under the exact name, never
  `victory-settings.txt.txt`), preserving F1 menu entries and making an
  automatic backup before resetting. Enabling **Mouse & Keyboard = ON**
  (`VICTORY_MNK=1`) works out-of-the-box via `Xiaohu-Launcher.cmd`
  (automatically wires `VICTORY_MNK_BINDINGS` to `%LOCALAPPDATA%\victory\bindings.ini`
  with automatic fallback defaults).
- **Report:** Runs the upgraded privacy-safe **`REPORT.cmd`** diagnostics with
  a one-click **Copy** button.
- **Help:** Direct links to the logs folder, `HOW-TO-RUN.md`, and `kbm.md`.

Console launchers **`PLAY_FRAMEGEN.cmd`** (press Enter for default Mode 3, or
`PLAY_FRAMEGEN.cmd preload` / `check` / `report`), **`PLAY_16GB.cmd`**, and
**`REPORT.cmd`** all remain fully supported. `Xiaohu-Launcher.cmd selftest`
verifies the launcher window without displaying it.

### 2. 16 GB RAM & 8 GB VRAM setup

Xiaohu v2.3 ships a built-in RAM reduction stack (`-2.9` to `-4.2 GiB` lower
private RAM than v2.2 with **zero texture-quality reduction**), plus dedicated
protections for 16 GB RAM PCs and 8 GB GPUs:

- **16 GB RAM PCs (`<= 20 GiB` detected):**
  - Xiaohu automatically enables core 16 GB RAM savings (`VICTORY_NO_MIRROR`,
    `VICTORY_TEX_COPIES_RELEASE`, `VICTORY_TEXTURE_SUPERSEDED`) and warns if
    your Windows total commit limit (RAM + pagefile) is below 36 GB.
  - For the tightest RAM budget (Series S, Frame Gen OFF, adaptive VRAM/BAR/L0
    caps, 6 pipeline workers, periodic allocator trimming), launch via
    **`PLAY_16GB.cmd`** or select the **16 GB RAM** card in `Xiaohu-Launcher.cmd`.
  - **SSD pagefile guidance:** Set a **24-32 GB Windows pagefile on an NVMe SSD**
    (or System Managed on an SSD with 35-40+ GB free), and close Chrome/browsers
    or heavy background apps before launching.
- **8 GB VRAM GPUs (`< 10 GB` detected) & Mode 16 visual/streaming fixes:**
  - Automatic 8 GB VRAM protection (`VICTORY_VRAM_TIGHT=1` + adaptive texture
    headroom) prevents VRAM-to-RAM overflow stutters while keeping full
    dedicated VRAM utilization (~6.8-7.2 GB usable under Mode 16 with FG OFF,
    and safe headroom with FG ON). Mode 7 (`LOW SPEC`) is also available in the
    launcher.
  - Mode 16 includes clean **boat** hull and floating **package** texture
    reclamation fixes (pool-aware keep-free admission + transient staging OOM
    recovery), **cutscene** texture-streaming & 6-worker PSO priority fixes,
    flash-free sharp **clothes** mip upgrades, >2 MiB vehicle mesh fixes, and
    the RT-OFF indoor white **bloom** fix (`VICTORY_INDOOR_BLOOM_FIX=1`).

### 3. DualSense (PS5) button icons & adaptive triggers

Opt-in support for Sony **DualSense** and **DualSense Edge** controllers over
native **USB** or **Bluetooth** HID (no DS4Windows or Steam Input required):

- **PlayStation button icons:** Open **F1 > DUALSENSE BUTTON ICONS** -> **ON**
  or **AUTO** (`VICTORY_DS5_ICONS=1` / `auto`), then **SAVE AND RESTART NOW**.
  Draws Cross/Circle/Square/Triangle, L1/R1/L2/R2/L3/R3, Touchpad, Options, and
  4-arrow D-pad procedurally in memory (zero Sony artwork shipped, zero game
  files modified).
- **Adaptive triggers:** Open **F1 > DUALSENSE ADAPTIVE TRIGGERS** -> **ON**
  (`VICTORY_DS5_TRIGGERS=1`, plus `2` Fixed Test and `3` Demo Presets), then
  restart. Sends native USB (`0x02`) and Bluetooth (`0x31` with IEEE CRC-32)
  trigger-effect packets alongside normal main rumble, and automatically
  releases trigger resistance on exit or F1 restart. Xbox pads and DualShock 4
  are unaffected.

### 4. Hardware Ray Tracing (DXR 1.1) -- opt-in F1 toggle

- **Default (`RT-OFF`, `VICTORY_HW_RT=0`):** Maximum performance, zero RT
  overhead, and improved ambient indirect lighting/reflections (stored in
  `host-pipelines.bin`).
- **Opt-in (`RT-ON`, `VICTORY_HW_RT=1`):** Enable **F1 > RAY TRACING** and
  restart to run native **DXR 1.1** hardware ray tracing with RT shadow/reflection
  fixes, Enhanced `UAV->SRV` skinned-mesh sync, BLAS LRU eviction protection,
  and DXR 1.1 perf/VRAM optimizations (`VICTORY_HW_RT_PERF=1`).
- **Completely separate RT-ON / RT-OFF caches:** After your one-time v2.3
  shader preload, RT-OFF (`host-pipelines.bin`) and RT-ON
  (`host-pipelines-rt.bin`) maintain completely separate shader and pipeline
  caches, so toggling RT-ON / RT-OFF never invalidates the other cache.

### 5. Standalone `victory.exe` & Windows 10 notes

1. If you use standalone `victory.exe` directly, place it next to
   `game_scarlett_master.exe` in **your own dump** of Xbox Series build v1.0.2.1.
2. Double-click it (if Windows SmartScreen prompts: "More info" -> "Run anyway").

- The first start offers to download NVIDIA's DLSS files (~70 MB from NVIDIA's
  GitHub) or AMD's FidelityFX SDK files (~85 MB from AMD's GitHub) depending on
  your GPU. Neither vendor's DLLs are bundled in this repository.
- Settings, saves, caches, logs, and downloaded SDKs are stored under
  `%LOCALAPPDATA%\victory`. Set `VICTORY_HOME` (e.g., `setx VICTORY_HOME D:\victory`)
  to move them off `C:`.
- **Windows 10 (Direct3D 12 Agility SDK):** Windows 10's built-in D3D12 stops at
  Shader Model 6.5, whereas translated shaders need 6.6. The first start on
  Windows 10 automatically fetches Microsoft's signed `D3D12Core.dll` (~22 MB
  from nuget.org, verified against Microsoft's signature and SHA-256) into
  `D3D12\` beside `victory.exe` (`victory.exe get-d3d12` or `Get-D3D12.cmd`).
  Windows 11 uses its built-in runtime.
- **System requirements:** Windows 10 or 11 (64-bit), a **64-bit CPU with AVX2 /
  x86-64-v3** (Intel Haswell 2013+ or AMD Ryzen/Zen; verified pre-flight by
  `scripts/cpu-check.ps1`), an SSD, **16 GB RAM** (with `PLAY_16GB.cmd` + 24-32 GB
  SSD pagefile) or **32 GB+ RAM recommended**, and an **NVIDIA GeForce RTX** or
  **AMD Radeon (RDNA 2/3/3.5/4)** GPU with a recent driver. This repository and
  its releases contain no game files.
- **First-start auto-warmup:** A brand-new `victory.exe` warms up for ~20 seconds
  on its first run and restarts itself once (recorded in `%LOCALAPPDATA%\victory\warmed`).
- <a id="mfg-unlocker"></a>**RTX 20 and 30 cards: optional third-party
  [MFG Unlocker](https://github.com/dashdogy/MFG-Unlocker) mod.** Off by default
  (**F1 > MFG UNLOCKER > ON**, then restart; or `victory.exe get-mfg`). Not made
  or supported by NVIDIA or by this fork; **AMD FSR 3 FG (2x) with Reflex** or
  **NVIDIA VFG (`Get-NVIDIA-VFG.cmd`)** are the supported frame-generation paths
  on RTX 20/30 cards. If anything goes wrong with the mod, disable it in F1 (or
  add `VICTORY_MFG_UNLOCKER=` to `victory-settings.txt`).

### 6. In-game controls & HUD

- **F1** opens the modern translucent obsidian + amber glass **Xiaohu**
  settings overlay (`XIAOHU // SETTINGS`: anti-aliased `Segoe UI` typography,
  pure-Rust SDF vector icons, 6-section sidebar, glowing toggle switches,
  rounded dropdowns, and keybind footer rendered via a lazy 1-quad alpha blit
  only while open). When closed, gameplay cost is **`0.000 ms`** (`0 B` steady
  upload), paired with a sleek **`126 KiB` 1 Hz corner FPS pill** (`FPS` / `FG`,
  29.1x smaller than the full menu, zero per-frame heap allocations).
- **Mouse & Keyboard (`VICTORY_MNK=1`):** Setting `Mouse & Keyboard = ON` works
  out-of-the-box via `Xiaohu-Launcher.cmd` (`VICTORY_MNK_BINDINGS` auto-wired
  to `%LOCALAPPDATA%\victory\bindings.ini` with automatic defaults).
- **F2** opens Foxhound mouse/keyboard controls (when `MOUSE AND KEYBOARD = FOXHOUND`).
- **F3** toggles the live stats panel (FPS, FG, draws, GPU/CPU, RAM/VRAM).
- **F4** opens the Mapper multi-profile controller/KBM overlay (`XIAOHU // ...`).

### 7. Building it yourself instead

Install [Rust](https://rustup.rs) (toolchain pinned in `rust-toolchain.toml`) and
the [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
with "Desktop development with C++", then in PowerShell:

```powershell
git clone <this repository's URL>
cd VIctory-NVIDIA
.\Get-NVIDIA-DLSS.cmd    # NVIDIA RTX cards (or .\Get-AMD-FSR.cmd for AMD Radeon)
.\Xiaohu-Launcher.cmd
```

Or launch directly from PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\play-nvidia.ps1 -Exe 'D:\Games\MyDump\game_scarlett_master.exe'
```

Put the path to **your** `game_scarlett_master.exe` in the last line. The
first build compiles with `x86-64-v3` + thin LTO (~2.5 minutes).

Options, requirements in full, and details are under [How to run it](#how-to-run-it).

A fork of [VIctory](https://github.com/Marvisak/VIctory), a compatibility layer
that runs an Xbox Series title natively on Windows from files **you** supply,
tuned for **NVIDIA RTX** and **AMD Radeon** cards.

> **This repository contains no game files, code or assets.** You need your
> own legally obtained copy of the title. It is not affiliated with or endorsed
> by the title's developer or publisher, nor by NVIDIA. See
> [docs/asset-policy.md](docs/asset-policy.md).

## Built from many projects, and from running every one of them

This repository did not come from one place, and the base it stands on today
is the end of a long comparison, not the start of the work. Over several weeks
we built, ran and measured many projects on the same NVIDIA PC: Leonida,
[Marvisak's VIctory](https://github.com/Marvisak/VIctory),
[fxceless's fork](https://github.com/fxceless/victory-fork),
[the 7900 XTX fork](https://github.com/avatarmanz/VIctory-7900XTX),
[Belobug's](https://github.com/Belobug/VIctory-Belobug-AMD),
[DexNom's](https://github.com/DexNom/VIctory),
[CGBJ's cool_fox](https://github.com/codec-d/cool_fox), Kelvaroq's, Neptune,
xcl (another layer for the same title) and then
[foxhound](https://github.com/readmet3xt-lab/foxhound). On each we found what
stopped it on an RTX card, fixed or worked around it, measured the result, and
carried what we learned to the next. Every pull request sent here was built
and run on the same card before it was merged. No single project got here
alone, and choosing the base that runs best was only one result of that work.

### What this fork brings

Not one fix but a long line of them: days of work, much of it around the clock,
across every one of those codebases, more than 300 measured runs on the same
RTX PC, and each fault chased towards its cause before the next build. In rendering, in
speed, in the picture and in simply being able to play it:

**Rendering fixes**

- **Draws no longer skipped on NVIDIA.** NVIDIA caps the view heap below what
  the title asks for; thousands of draws a frame were dropped, the screen
  rarely updated and the character jumped from place to place. The pool of
  descriptor slots was reworked until almost none were.
- **Menus, loading screens and subtitles on Series S**, black until then (the
  interface plane laid over the game), and **faces that move** (their network
  carried through as integers): ported from fxceless's pull requests 1189 and
  927 and made to work on this card.
- **The intro video without flicker**: its frames came out of order.
- **Black blobs gone**: a single bad number from a shader, spread by blur and
  the upscaler into patches on faces and in the air, is caught where it is
  written.
- **White, hazy rooms explained and tamed**: the title's ray tracing was
  running with its structure builder off, so every ray missed. Which passes
  can be left out without filling the picture with rainbow glitter was worked
  out pass by pass.
- **The ray-tracing structure builder running on NVIDIA**, on CGBJ's renderer:
  the draws dropped for it went from thousands a frame to one.
- **White-outs with black holes further into the game** followed up in frames
  captured in play: thousands of draws a frame were being dropped there for
  that same missing structure.

**Speed**

- **Memory compares moved to the card**: 11 to about 22 frames a second on the
  base of the time.
- **Settings measured, not guessed**: one switch at a time, on the same scene,
  run after run.
- **The base itself chosen by measurement**: the same rooms went from 15-17
  frames a second to 26-30, at a higher resolution.
- **The 30 frames a second were the title's own frame interval**, not the
  layer's limit: found, and lifted.

**Picture and frames**

- **DLSS in place of the title's upscaler**, with its model and mode to choose.
- **DLSS frame generation with up to six frames shown for each one rendered**,
  switched and changed while playing, without a restart, once it was on at the
  start or made ready with `-FrameGenReady` (foxhound's is 2x, set at the start). By Streamline's own count it shows exactly 2, 4 and 6.
- **Why frame generation showed nothing on a full 12 GB card**, found and
  fixed: the card's memory is now shared out so that it has room.
- **The frame rate at the top left of the picture**: frames rendered a second
  and, with frame generation, frames shown (`FPS: 28.4  FG: 170.4`).

**Playing it**

- **The F1 settings menu**, in every build: DLSS, frame generation, frame rate
  cap, console profile, picture size, the light estimates and the main speed
  switches, saved to `victory-settings.txt` and applied at the next start
  ("SAVE AND RESTART NOW" does that for you; lines marked LIVE change at once).
- **The F3 stats panel**, in every build: frame rate and frame time, frames
  shown with frame generation, draws, how busy the GPU and the submitting
  thread are, copies, RAM and VRAM. The menu switches it too.
- **Open water without dark blocks.** Two of the title's water light programs
  run on 32-lane cards only in a form that left whole tiles of the sea dark
  (around boats, along shores, under bridges) and cost about 15 ms of the
  card a frame. They are left out there: no blocks and 30 fps instead of 25
  on the first boat ride (RTX 5070), with water that is darker and bluer.
  WATER LIGHT in the menu (`VICTORY_WATER_LIGHT=1`) runs them again.
  `--set VICTORY_WATER_VOLUME_PORTALS=1` separately enables an experimental
  lowering for the volume-portals compute shader on 32-lane hosts. An explicit
  `VICTORY_WAVE_WIDE` setting takes precedence.
- **One command to play**: the launcher builds the layer the first time and
  applies what the menu saved.
- **`Get-NVIDIA-DLSS.cmd`**: the eight NVIDIA files that are loaded, about
  70 MB, taken out of NVIDIA's 263 MB release without downloading the rest.
  NVIDIA's licence does not let a repository carry them, so they come from
  NVIDIA.

**Tested, not assumed**

- Every pull request sent here was read line by line and, where it touched the
  game, built and run on this card before it was merged: ten so far.

Where each of these is today: this fork's own code in this tree is the F1
menu, the stats panel in every build, the water light switch, frame
generation from 2x to 6x with its live switching and memory handling, the
lifted frame rate cap, the frame rate line, the launcher and the NVIDIA file
fetcher. The foxhound line carries the descriptor slots, the
compares on the card, the interface plane and the face network in its own
form. The black-blob scrub, the graphics card picker and the ray-tracing
builder path are in this repository's history, and come over as this base
turns out to need them.

### The base since 2026-11-26: foxhound

On 2026-11-26 this fork moved onto
[readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound)
(`02fc18a`, GPL-3.0-or-later). On the same PC it ran the same rooms at close to
twice the frame rate of what this fork had, at a higher resolution, so its
tree is now this one's, with its history kept, and this fork's own additions
are on top. What foxhound is and how it got there is in its own README, kept as
[docs/README-foxhound.md](docs/README-foxhound.md); its measurements are in
[docs/findings.md](docs/findings.md).

What foxhound brings:

- the Series X profile at a native 2560x1440;
- DLSS Super Resolution and DLSS Frame Generation through NVIDIA Streamline,
  loaded when the game runs (nothing of NVIDIA's is needed to build);
- an estimate of indirect light and of reflections in place of the title's ray
  tracing, and fewer stalls at scene cuts.

What this fork has on top of it is under
[What this fork brings](#what-this-fork-brings) above.

## Where it stands

Tested on one PC: Windows 11, Ryzen 7 9800X3D, 64 GB RAM, **GeForce RTX 5070
12 GB**; the title's Xbox Series build v1.0.2.1, Series X profile, 2560x1440
output, DLSS Quality. Frame rates are the layer's own count, in the opening
rooms.

| | |
|---|---|
| Opening rooms | mostly 26-30 frames a second rendered (33-38 ms a frame) |
| Frame generation | 2x to 6x on top of that: by Streamline's own count, exactly 2, 4 and 6 frames shown for each one rendered |
| Device losses, crashes | none in the measured runs |
| Before this base (Series S, 720p to 1080p by DLSS) | 15-17 frames a second in the same rooms |

foxhound's own measurements, on an RTX 4070 SUPER, are in its README.

What is known to be wrong or opt-in:

- **Ray tracing is OFF by default (`RT-OFF`).** An improved indirect-light and
  reflection estimate runs by default for maximum FPS. Opt-in **DXR 1.1
  Hardware Ray Tracing (`RT-ON`)** is available in **F1 > RAY TRACING**
  (`VICTORY_HW_RT=1`) with RT shadow/reflection/skin-sync fixes and
  `VICTORY_HW_RT_PERF=1` optimizations. RT-OFF (`host-pipelines.bin`) and
  RT-ON (`host-pipelines-rt.bin`) keep completely separate caches.
- **Frame generation needs room in the card's memory.** The layer fills the
  card with textures up to its budget; with frame generation on from the start
  the launcher reserves headroom automatically (and 8 GB cards engage
  `VICTORY_VRAM_TIGHT=1` automatically). Switched on mid-run from F1 on a full
  card it can still report budget pressure until restarted.
- **Frames are only generated while the game's window has the focus**, and
  about a second passes after a change before they come.
- **One-time v2.3 shader preload:** Because v2.3 includes updated DXR 1.1 and
  shader optimizations, click the 1-click **Preload Shaders** button in
  `Xiaohu-Launcher.cmd` (or run `PLAY_FRAMEGEN.cmd preload`, ~5-10 min) once on
  first launch or when upgrading from v2.2. Your saves and settings in
  `%LOCALAPPDATA%\victory` stay 100% intact, and toggling RT-ON / RT-OFF
  afterward keeps completely separate `host-pipelines.bin` vs
  `host-pipelines-rt.bin` caches.
- "SAVE AND RESTART NOW" can occasionally leave the old game's process behind
  without a window; it clears on PC restart.
- What foxhound lists as wrong (the heat-haze pass left out, occasional hitches
  in cutscenes) applies here too.

## How to run it

You need Windows 10 or 11 (64-bit), a **CPU with AVX2 / x86-64-v3** (Intel
Haswell 2013+ or AMD Ryzen/Zen), an **SSD**, **16 GB RAM** (with `PLAY_16GB.cmd`
+ a 24-32 GB SSD pagefile) or **32 GB+ RAM recommended**, an **NVIDIA GeForce
RTX** or **AMD Radeon (RDNA 2/3/3.5/4)** card with a recent driver (hardware-accelerated
GPU scheduling enabled for frame generation; more than 2x DLSS FG needs an RTX 50),
and **your own dump** of the title's Xbox Series build v1.0.2.1 (the folder with
`game_scarlett_master.exe`). To build from source yourself, also install
[Rust](https://rustup.rs) (toolchain pinned in `rust-toolchain.toml`) and Visual
Studio Build Tools with "Desktop development with C++".

```powershell
git clone <this repository's URL>
cd VIctory-NVIDIA
copy victory.example.toml victory.toml      # then set game_dir to your dump's folder, outside this one
.\Get-NVIDIA-DLSS.cmd                        # NVIDIA RTX: DLSS + DLSS FG files (~70 MB)
.\Get-AMD-FSR.cmd                            # AMD Radeon (or RTX 20/30 FSR 3 FG): FidelityFX SDK v2.4.0 (~85 MB)
.\Get-D3D12.cmd                              # Windows 10 only: Microsoft D3D12 Agility SDK (~22 MB)
.\Xiaohu-Launcher.cmd                        # Recommended GUI launcher (Mode 3 preselected)
```

- `Get-NVIDIA-DLSS.cmd` fetches NVIDIA's files from
  [NVIDIA-RTX/Streamline](https://github.com/NVIDIA-RTX/Streamline) into
  `nvidia-sdk\` (git-ignored). `Get-AMD-FSR.cmd` fetches AMD's three signed
  FidelityFX SDK v2.4.0 DLLs from
  [GPUOpen-LibrariesAndSDKs/FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)
  into `amd-sdk\FidelityFX\bin` (git-ignored). `Get-NVIDIA-VFG.cmd` fetches
  optional NVIDIA Video Effects VFG (~210 MB) into `nvidia-sdk\vfg`. All vendor
  files remain under their respective vendor licences and are never bundled in
  this repository. Nothing is downloaded until you run those scripts or confirm
  the prompt (`VICTORY_STREAMLINE_DIR` / `VICTORY_FIDELITYFX_DIR` override the
  folder paths).
- **`PLAY_FRAMEGEN.cmd`** supports `1..7` (Enter defaults to **Mode 3 Recommended**),
  `preload` (1-click shader precompile without launching gameplay), `check`
  (pre-flight PC & shader-cache check), and `report` (same as **`REPORT.cmd`**).
- **`PLAY_16GB.cmd`** starts the dedicated 16 GB RAM profile (Series S, Frame
  Gen OFF, adaptive VRAM/BAR/L0 memory caps).

`scripts\play-nvidia.ps1` is `scripts\play-foxhound.ps1` under its original
script name; its options:

| Option | What |
|---|---|
| *(none)* | Series X profile, 2560x1440, DLSS/FSR Quality, no frame rate cap, frame generation ready |
| `-FrameGen`, `-FrameGenX 4` | frame generation on from the start, 2 to 6 frames shown for each one rendered |
| `-Dlss off` / `dlaa` / `balanced` / `performance` | the title's own upscaling, or another DLSS/FSR quality preset |
| `-Fps 60` | a frame rate cap (30 is the title's own) |
| `-SeriesS` | the Series S profile: 1280x720 inside, faster, softer (**Mode 3 default**) |
| `-Res 1080to1440` / `4k` | scene at 1080p upscaled by the title / stock 3840x2160 output |
| `-FrameGenReady` | frame generation made ready but off, so F1 can toggle it live |
| `-FgType auto` / `dlss` / `fsr` / `fsr4` / `vfg` | which frame generator (`auto` picks DLSS on RTX 40/50, FSR 4/3 on AMD RDNA 2/3/3.5/4, FSR 3 or VFG on RTX 20/30) |
| `-Ram16GB` / `-NoRam16GB` | force or suppress automatic 16 GB RAM savings (`<= 20 GiB` auto-detected) |
| `-Card8GB` / `-NoCard8GB` | force or suppress automatic 8 GB VRAM profile (`< 10 GB` auto-detected) |
| `-PreloadOnly` | precompile shaders & record `preloaded-keys.txt` without launching the game |
| `-Build diag` | diagnostics build (slower; captures, timelines, recording time in F3) |
| `-More @{VICTORY_X='1'}` | add or override any `VICTORY_*` switch |

What the F1 menu saved (`victory-settings.txt`) applies over launcher defaults
at every start; delete that file (or use Settings > Reset in `Xiaohu-Launcher.cmd`)
to return to defaults. Full screen: start the game, then run
`.\scripts\fullscreen.ps1` in another window. Logs go to
`%LOCALAPPDATA%\victory\logs`, saves to `%LOCALAPPDATA%\victory\data`.

If the menu works but loading a scene closes the game or stutters on 16 GB RAM
or 8 GB VRAM, use `PLAY_16GB.cmd`, ensure a 24-32 GB pagefile on an SSD, and
see the [Windows memory troubleshooting guide](docs/windows-memory.md).

## How it works, and the findings

- [docs/README-foxhound.md](docs/README-foxhound.md): foxhound's own README
  (set-up by hand, warming up, its switches).
- [docs/architecture.md](docs/architecture.md): the layer's parts.
- [docs/findings.md](docs/findings.md): measurements behind the choices.
- [docs/dlss.md](docs/dlss.md): DLSS and Frame Generation.
- [docs/linux-proton.md](docs/linux-proton.md): building on Linux and first
  runs under Proton (experimental).
- [docs/fork-ray-tracing.md](docs/fork-ray-tracing.md): the title's ray tracing
  and the light estimate.
- [docs/asset-policy.md](docs/asset-policy.md): what may and may not be in this
  repository.

## Credits

Xiaohu stands on the shoulders of many open-source contributors; upstream
history and **GPL-3.0-or-later** attributions are preserved throughout:

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its
  contributors (GPL-3.0-or-later): the loader, runtime services, Direct3D 12
  back end, shader recompiler, and camera-pose extraction.
- **[foxhound](https://github.com/readmet3xt-lab/foxhound)** by
  readmet3xt-lab and its contributors (GPL-3.0-or-later): the base of this fork
  since 2026-11-26, Series X 1440p pipeline, Streamline integration, ambient
  light/reflection estimates, and F2 mouse/keyboard controls.
- **Darner** (`Darner` and its contributors, including Darner contributors,
  `ggwp`, `dutchmega`, `hatch`, GPL-3.0-or-later): AMD PC FidelityFX FSR 3.1/4
  upscaler and FSR 3/4 ML frame generation (including HDR10 & RDNA 2/3/3.5/4
  support and breakable-glass fix), DXR 1.1 Hardware Ray Tracing, DualSense PS5
  procedural icons and USB/BT adaptive triggers, sequential upload slicing,
  VRAM/RT QoL fixes, and preload scheduling.
- **SmXme** (`SmXme/Victory-NVIDIA`) & **invismann**: black beach/shore sand
  fix and diagnostic contributions.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**,
  **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)**,
  **[codec-d/cool_fox](https://github.com/codec-d/cool_fox)**,
  **[DexNom/VIctory](https://github.com/DexNom/VIctory)**,
  **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**,
  and the other contributors credited in `docs/README-foxhound.md`.
- Everyone who sent pull requests, logs, `REPORT.cmd` diagnostics, and
  multi-GPU / 16 GB RAM / 8 GB VRAM / RT test feedback (including save-sharing
  testers [DueTonight](https://github.com/DueTonight) and
  [mikan123pro](https://github.com/mikan123pro)).
- NVIDIA Streamline, DLSS, Reflex, and Video Effects (VFG) are NVIDIA's; AMD
  FidelityFX SDK (FSR 3 / 3.1 / 4) is AMD's; D3D12 Agility SDK is Microsoft's.
  All vendor runtimes are fetched directly from their respective official
  releases at user request and loaded at run time.
- Much of this fork's code was written with
  [Claude Code](https://claude.com/claude-code).

## License

**GPL-3.0-or-later**, matching VIctory, foxhound, and Darner. See
[LICENSE](LICENSE); the single non-GPL exception file is documented in
[docs/asset-policy.md](docs/asset-policy.md).
