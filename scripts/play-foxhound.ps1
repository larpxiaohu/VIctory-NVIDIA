# Xiaohu launcher script: starts your own copy of the title (foxhound base) with the settings tested on an RTX 4070 SUPER (Series X profile,
# 2560x1440 output, DLSS Quality when NVIDIA Streamline is set up).
#
#   .\scripts\play-foxhound.ps1 -Exe 'D:\MyDump\game_scarlett_master.exe'
#   .\scripts\play-foxhound.ps1 -Exe ... -Dlss off            the title's own upscaling, no DLSS
#   .\scripts\play-foxhound.ps1 -Exe ... -Dlss balanced -FrameGen
#   .\scripts\play-foxhound.ps1 -Exe ... -SeriesS             Series S profile (1280x720 inside, faster, softer)
#   .\scripts\play-foxhound.ps1 -Exe ... -Build diag          diagnostics build (slower; captures, timelines)
#   .\scripts\play-foxhound.ps1 -Exe ... -More @{VICTORY_AMBIENT_SPECULAR='0'}   add or override switches
#
# In the game, F1 opens a settings menu (arrow keys pick and change, Enter does it). What it saves goes to
# victory-settings.txt in the repository's folder and is applied here at every start, over the options above
# and -More;
# delete that file to go back to them.
#
# Build first (README). Run from a normal window, not as administrator. Each run writes a log to
# %LOCALAPPDATA%\victory\logs. Every VICTORY_... switch is described in a comment where the code reads it.
param(
    [Parameter(Mandatory)][string]$Exe,
    [ValidateSet('diag', 'release')][string]$Build = 'release',
    [switch]$SeriesS,
    # 1440: output and scene 2560x1440 (Series X, the image is patched); 1080to1440: scene 1920x1080 upscaled by
    # the title; 4k: the stock Series X output (3840x2160).
    [ValidateSet('1440', '1080to1440', '4k')][string]$Res = '1440',
    # DLSS Super Resolution in place of the title's upscaling; needs NVIDIA Streamline (README).
    [ValidateSet('off', 'dlaa', 'quality', 'balanced', 'performance')][string]$Dlss = 'quality',
    # DLSS Frame Generation (RTX 40 or later, hardware-accelerated GPU scheduling on); needs DLSS.
    [switch]$FrameGen,
    # Frames shown for each one rendered with -FrameGen: 2 to 6 (more than 2 needs an RTX 50; the layer asks the
    # driver how many this card does and gives no more).
    [ValidateRange(2, 6)][int]$FrameGenX = 2,
    # Frame generation is made ready at every start with Streamline, on or off, so that the F1 menu switches it
    # and changes its amount while playing. Only with -FrameGenReady now: ready but off, Streamline's swap chain
    # held this PC's frames at 14 a second (20 without), so frame generation off is off unless asked.
    [switch]$FrameGenReady,
    # (The default now; still taken.)
    [switch]$NoFrameGenReady,
    # Which frame generation: auto (DLSS Frame Generation where it runs, AMD PC FSR 4 / FSR 3 on Radeon
    # RDNA 2/3/3.5/4, else AMD's FSR 3), dlss, fsr (FSR 3 even on an RTX 40/50; 2X only), fsr4 (AMD PC
    # FidelityFX FSR 3.1/4 upscaler + FSR 4 / FSR 3 FG; 2X only), or vfg (optional NVIDIA Video Effects,
    # 2X-6X on RTX + CUDA 12). Needs AMD's FidelityFX DLLs (VICTORY_FIDELITYFX_DIR, else
    # amd-sdk\FidelityFX\bin here, where Get-AMD-FSR.cmd puts them).
    [ValidateSet('auto', 'dlss', 'fsr', 'fsr4', 'vfg')][string]$FgType = 'auto',
    # Frames begin every 1/Fps s whatever the title asks (it asks 1/30). 1000, the default: no cap, a frame
    # begins as soon as the last is done. 30: the title's own rate.
    [ValidateRange(1, 1000)][int]$Fps = 1000,
    # -Fps also gives the title its own frame rate (VICTORY_FRAME_INTERVAL_MS), so that its simulation steps by the
    # time that passed: with only our clock faster, each frame still moved game time 1/30 s and above 30 fps the game
    # ran fast. -FixedStep: our clock alone (VICTORY_FRAME_INTERVAL_US), as before.
    [switch]$FixedStep,
    # Every shader and the loading pipelines made first (`victory preload`), then the game; the F1 menu's
    # PRELOAD SHADERS starts this again with it.
    [switch]$Preload,
    # Run `victory preload` with this start's full settings and exit without starting the game (used by the
    # launcher's "Preload Shaders" button and `PLAY_FRAMEGEN.cmd preload`).
    [switch]$PreloadOnly,
    # The picture fixes, on by default since v1.9 ($settings below): VICTORY_BVH_MISS=1, VICTORY_NAN_SCRUB=1 and
    # VICTORY_BVH_MISS_SHADE=1. -PictureFixes (the default now; still taken). -NoPictureFixes leaves the fixes
    # unset, as before v1.9 (and wins over -PictureFixes); the fixes are keys of the shader cache, so switching
    # either way translates shaders again as they are needed.
    [switch]$PictureFixes,
    [switch]$NoPictureFixes,
    # Darker water, faster on GPU-limited PCs (VICTORY_WATER_LIGHT=0; without it unset, as before).
    [switch]$LowWaterLight,
    # The 8 GB profile ($card8 below), on by itself on a card with less than $card8BelowMB MB of its own memory:
    # -Card8GB turns it on on any card, -NoCard8GB off on any card (and wins over -Card8GB).
    [switch]$Card8GB,
    [switch]$NoCard8GB,
    # Extra Private RAM savings ($ram16Auto below), on by itself on a PC with less than $ram16BelowMB MB (20 GiB)
    # of physical RAM: -Ram16GB turns it on on any PC, -NoRam16GB off on any PC (and wins over -Ram16GB).
    [switch]$Ram16GB,
    [switch]$NoRam16GB,
    # The 16 GB RAM profile ($ram16Settings + Set-Ram16Settings below): Series S, frame generation off, adaptive VRAM/BAR balance and lower RAM caps.
    # Also turned on by VICTORY_RAM16_PROFILE=1 in victory-settings.txt or the environment; off by default.
    [switch]$Ram16,
    # Skip the VICTORY_SMALL_RAM_WINDOWS=1 profile, including on F1 restarts.
    [switch]$NoSmallRamWindows,
    # Skip the one-time Direct3D 12 runtime download on Windows 10.
    [switch]$NoD3D12,
    [hashtable]$More = @{}
)
$reportDetails = $env:VICTORY_REPORT_DETAILS -eq '1'
$launchReasons = @()
$repo = Split-Path $PSScriptRoot -Parent
# The options the F1 menu's restarts start this script again with (VICTORY_MENU_ARGS, after `& '<this script>'`):
# this start's own, as given on its command line, and -More. The menu's saved choices still go over them at the
# next start, as at every start. The switches of this start are cleared at the restart (below, before the game),
# so what is not here was lost: a restart from PLAY_FRAMEGEN.cmd came back without -FrameGen, -Dlss, -SeriesS and
# its -More (the thread pools), unless the menu had saved them. `victory play` keeps its own the same way.
function Format-RestartArgs([hashtable]$Given, [hashtable]$More) {
    $q = { param($t) "'" + ("$t" -replace "'", "''") + "'" }
    $a = @("-Exe $(& $q $Given.Exe)", "-Build $($Given.Build)")
    if ($Given.SeriesS) { $a += '-SeriesS' }
    if ($Given.NoSmallRamWindows) { $a += '-NoSmallRamWindows' }
    if ($Given.NoD3D12) { $a += '-NoD3D12' }
    $a += "-Res $(& $q $Given.Res)", "-Dlss $(& $q $Given.Dlss)"
    if ($Given.FrameGen) { $a += '-FrameGen' }
    $a += "-FrameGenX $([int]$Given.FrameGenX)"
    if ($Given.FrameGenReady -and -not $Given.NoFrameGenReady) { $a += '-FrameGenReady' }
    $a += "-FgType $(& $q $Given.FgType)", "-Fps $([int]$Given.Fps)"
    if ($Given.FixedStep) { $a += '-FixedStep' }
    if ($Given.NoPictureFixes) { $a += '-NoPictureFixes' } elseif ($Given.PictureFixes) { $a += '-PictureFixes' }
    if ($Given.LowWaterLight) { $a += '-LowWaterLight' }
    if ($Given.NoCard8GB) { $a += '-NoCard8GB' } elseif ($Given.Card8GB) { $a += '-Card8GB' }
    if ($Given.NoRam16GB) { $a += '-NoRam16GB' } elseif ($Given.Ram16GB) { $a += '-Ram16GB' }
    if ($Given.Ram16) { $a += '-Ram16' }
    if ($More -and $More.Count) { $a += '-More @{' + (@($More.Keys | Sort-Object | ForEach-Object { "$(& $q $_)=$(& $q $More[$_])" }) -join ';') + '}' }
    $a -join ' '
}
function Set-WindowsReadDefaults([hashtable]$Settings, [int]$WindowsBuild) {
    if ($WindowsBuild -lt 22000) { $Settings.VICTORY_READ_BOUNCE = '1' }
}

# The switches of a start, in $Settings (from the options): -More over the options, what the F1 menu saved over
# both (an empty value unsets). The menu wins over -More: -More comes back at every restart from the menu
# (above), and a switch that is also a menu item (VICTORY_LEAVE_OUT, which PLAY_FRAMEGEN's -FaceMeshFix puts in
# -More) would otherwise undo the player's choice at SAVE AND RESTART.
function Join-Settings([hashtable]$Settings, $Menu, [hashtable]$More) {
    foreach ($k in $More.Keys) {
        if ($k -eq 'VICTORY_TEXTURE_ROOM_PERCENT') { $Settings.Remove('VICTORY_FRAMEGEN_ROOM_RESERVE') }
        $Settings[$k] = $More[$k]
    }
    foreach ($k in $Menu.Keys) {
        if ($k -like 'VICTORY_MENU_*') { continue }
        if ($k -eq 'VICTORY_TEXTURE_ROOM_PERCENT') { $Settings.Remove('VICTORY_FRAMEGEN_ROOM_RESERVE') }
        if ($Menu[$k]) { $Settings[$k] = $Menu[$k] } else { $Settings.Remove($k) }
    }
}
# Applies $Card8 switches to $Settings without ever raising VICTORY_TEXTURE_ROOM_PERCENT upward
# (e.g., RTX 5060 8 GB with 4x MFG sets 74 %; $card8's 80 % must not clobber 74 -> 80).
function Set-Card8Settings([hashtable]$Settings, $Card8) {
    foreach ($k in $Card8.Keys) {
        if ($k -eq 'VICTORY_TEXTURE_ROOM_PERCENT' -and $Settings.ContainsKey($k)) {
            $cur = 0; $next = 0
            if ([int]::TryParse([string]$Settings[$k], [ref]$cur) -and [int]::TryParse([string]$Card8[$k], [ref]$next) -and $cur -lt $next) {
                continue
            }
        }
        $Settings[$k] = $Card8[$k]
    }
}
# Whether Frame Generation is active for Mode 16 BAR/headroom decisions (covers NVIDIA DLSS-G,
# FSR 3 on RTX 20/30, AMD PC FSR 4/3.1 on RDNA 2/3/3.5/4 where $noDlss=$true and $pcFsr=$true,
# and optional NVIDIA VFG).
function Test-Ram16FgOn([hashtable]$Settings, [bool]$NoDlss, [bool]$PcFsr) {
    return (-not $NoDlss -or $PcFsr) -and (
        ($Settings.VICTORY_FRAMEGEN -eq '1') -or
        ($Settings.VICTORY_FSR_FRAMEGEN -in @('1', '4')) -or
        ($Settings.VICTORY_VFG_X -and $Settings.VICTORY_VFG_X -ne '0')
    )
}
# Apply the 16 GB RAM profile with GPU-VRAM-aware and Frame-Generation-aware VRAM/BAR balance:
# - FG OFF + 8 GB (7,000-9,999 MB or -Card8GB): 92% texture room, 256 MB keep-free & first-upload
#   margins, 1280 MB BAR windows (up to 88% VRAM) so ~1.25 GB of loose windows move out of 16 GB RAM.
# - FG OFF + <=6 GB (1-6,999 MB): 90% room, 256 MB margins, 512 MB BAR windows (up to 85% VRAM).
# - FG OFF + 10-12 GB (10,000-13,999 MB): uncapped room (exe line_for ~91.5-93%), no keep-free
#   throttle, 1536 MB BAR windows (up to 88% VRAM).
# - FG OFF + 16+ GB (>=14,000 MB): uncapped room (exe line_for ~94.7-95%), no keep-free throttle,
#   2048 MB BAR windows (up to 88% VRAM).
# - FG OFF + unknown VRAM (0): conservative 90% room, 256 MB margins, 512 MB BAR windows (up to 85%).
# - FG ON (user re-enabled FG via F1): keep FG's own VRAM headroom (74% for 3x-6x, 80% on 8 GB 2x
#   or AMD FSR 4, 90%/86% on 10+ GB) and keep VICTORY_WINDOWS_BAR_MB=0 so FG never starves for VRAM.
function Set-Ram16Settings([hashtable]$Settings, $Ram16Base, [int64]$CardMB, [bool]$Card8On, [bool]$FgOn) {
    foreach ($k in $Ram16Base.Keys) { $Settings[$k] = $Ram16Base[$k] }
    if ($FgOn) {
        $Settings.VICTORY_WINDOWS_BAR_MB = '0'
        $Settings.Remove('VICTORY_WINDOWS_BAR_CEIL_PERCENT')
        if ($Card8On) {
            $Settings.VICTORY_TEXTURE_KEEP_FREE_MB = '512'
        } elseif ($CardMB -ge 10000) {
            $Settings.Remove('VICTORY_TEXTURE_KEEP_FREE_MB')
        } else {
            $Settings.VICTORY_TEXTURE_KEEP_FREE_MB = '256'
        }
        return
    }
    if ($Card8On) {
        if ($CardMB -gt 0 -and $CardMB -lt 7000) {
            $Settings.VICTORY_TEXTURE_ROOM_PERCENT = '90'
            $Settings.VICTORY_TEXTURE_KEEP_FREE_MB = '256'
            $Settings.VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB = '256'
            $Settings.VICTORY_WINDOWS_BAR_MB = '512'
            $Settings.VICTORY_WINDOWS_BAR_CEIL_PERCENT = '85'
        } else {
            $Settings.VICTORY_TEXTURE_ROOM_PERCENT = '92'
            $Settings.VICTORY_TEXTURE_KEEP_FREE_MB = '256'
            $Settings.VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB = '256'
            $Settings.VICTORY_WINDOWS_BAR_MB = '1280'
            $Settings.VICTORY_WINDOWS_BAR_CEIL_PERCENT = '88'
        }
    } elseif ($CardMB -ge 14000) {
        $Settings.Remove('VICTORY_TEXTURE_ROOM_PERCENT')
        $Settings.Remove('VICTORY_TEXTURE_KEEP_FREE_MB')
        $Settings.VICTORY_WINDOWS_BAR_MB = '2048'
        $Settings.VICTORY_WINDOWS_BAR_CEIL_PERCENT = '88'
    } elseif ($CardMB -ge 10000) {
        $Settings.Remove('VICTORY_TEXTURE_ROOM_PERCENT')
        $Settings.Remove('VICTORY_TEXTURE_KEEP_FREE_MB')
        $Settings.VICTORY_WINDOWS_BAR_MB = '1536'
        $Settings.VICTORY_WINDOWS_BAR_CEIL_PERCENT = '88'
    } else {
        $Settings.VICTORY_TEXTURE_ROOM_PERCENT = '90'
        $Settings.VICTORY_TEXTURE_KEEP_FREE_MB = '256'
        $Settings.VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB = '256'
        $Settings.VICTORY_WINDOWS_BAR_MB = '512'
        $Settings.VICTORY_WINDOWS_BAR_CEIL_PERCENT = '85'
    }
}
# Keep VICTORY_UPLOAD_GUARD / VICTORY_PLACED_COPIED / VICTORY_THIN_UPLOAD_ORDER strictly opt-in
# via victory-settings.txt or -More (do not auto-force under VICTORY_HW_RT=1, avoiding SetPredication
# GPU bubbles, submit-thread batch stalls, and extra twin copies).
function Set-HwRtDefaults([hashtable]$Settings, $Menu, [hashtable]$More) {
    $null = $Settings, $Menu, $More
}
# End of Format-RestartArgs.
# As given, before the menu's saved choices stand in for them below.
$given = @{
    NoSmallRamWindows = [bool]$NoSmallRamWindows
    NoD3D12 = [bool]$NoD3D12
    Ram16 = [bool]$Ram16
    Ram16GB = [bool]$Ram16GB; NoRam16GB = [bool]$NoRam16GB
    Build = $Build; SeriesS = [bool]$SeriesS; Res = $Res; Dlss = $Dlss; FrameGen = [bool]$FrameGen; FrameGenX = $FrameGenX
    FrameGenReady = [bool]$FrameGenReady; NoFrameGenReady = [bool]$NoFrameGenReady; FgType = $FgType; Fps = $Fps
    FixedStep = [bool]$FixedStep; PictureFixes = [bool]$PictureFixes; NoPictureFixes = [bool]$NoPictureFixes; LowWaterLight = [bool]$LowWaterLight; Card8GB = [bool]$Card8GB; NoCard8GB = [bool]$NoCard8GB
}
# The checks before the game loads and the card's memory for the 8 GB profile ($card8BelowMB, Get-CardOwnMB,
# Get-LaunchReadings, Format-LaunchChecks). Without that file: no checks and no profile by itself; the start goes on.
$checks = $false
try { . (Join-Path $PSScriptRoot 'launch-checks.ps1'); $checks = [bool](Get-Command Format-LaunchChecks -ErrorAction SilentlyContinue) } catch { }
# The F1 menu's "PRELOAD SHADERS" restarts this with -Preload (and VICTORY_PRELOAD=1, read here before the
# switches below are cleared).
$preload = $Preload -or $env:VICTORY_PRELOAD -eq '1'
$preloadThen = $env:VICTORY_PRELOAD_THEN   # the menu's line for after the preload (crates\victory-gpu\src\host\menu.rs)
$menuRestart = $env:VICTORY_MENU_RESTART   # an F1 menu restart (menu.rs; its tick, any non-empty value): carried to the game below
# What the F1 menu saved: its own choices (VICTORY_MENU_...) stand in for this script's options, and its
# switches go over the settings below. An empty value unsets a switch.
$menuFile = Join-Path $repo 'victory-settings.txt'
$menu = [ordered]@{}
if (Test-Path -LiteralPath $menuFile) {
    foreach ($line in Get-Content -LiteralPath $menuFile) {
        if ($line -match '^\s*(VICTORY_[A-Z0-9_]+)\s*=(.*)$') { $menu[$Matches[1]] = $Matches[2].Trim() }
    }
}
$ram16Request = if ($menu.Contains('VICTORY_RAM16_PROFILE')) { $menu['VICTORY_RAM16_PROFILE'] } else { $env:VICTORY_RAM16_PROFILE }
$ram16On = [bool]$Ram16 -or ($ram16Request -eq '1')
$fpsWanted = $Fps
if ($ram16On) {
    # 16 GB RAM profile defaults to Series S with frame generation off; explicit F1 menu choices still override.
    $SeriesS = $true
    $FrameGen = $false
    $FrameGenReady = $false
}
if ($menu.Contains('VICTORY_MENU_CONSOLE')) { $SeriesS = $menu['VICTORY_MENU_CONSOLE'] -eq 'series-s' }
if ($menu['VICTORY_MENU_RES'] -in '1440', '1080to1440', '4k') { $Res = $menu['VICTORY_MENU_RES'] }
if ($menu['VICTORY_MENU_DLSS'] -in 'off', 'dlaa', 'quality', 'balanced', 'performance') { $Dlss = $menu['VICTORY_MENU_DLSS'] }
$timesWanted = $FrameGenX
if ($menu.Contains('VICTORY_MENU_FRAMEGEN')) {
    # 0: off; 2 to 6: that many frames shown for each one rendered (1, from an older file: 2).
    $FrameGen = $menu['VICTORY_MENU_FRAMEGEN'] -match '^[1-6]$'
    if ($menu['VICTORY_MENU_FRAMEGEN'] -match '^[2-6]$') { $timesWanted = [int]$menu['VICTORY_MENU_FRAMEGEN'] }
}
if ($menu['VICTORY_MENU_FG_TYPE'] -in 'auto', 'dlss', 'fsr', 'fsr4', 'vfg') { $FgType = $menu['VICTORY_MENU_FG_TYPE'] }
# AMD FidelityFX FSR 3 / FSR 4 frame generation generates at most one frame per rendered frame (2X max).
# Cap before choosing VICTORY_TEXTURE_ROOM_PERCENT so FSR never gets DLSS 3X-6X's tighter 74% budget.
if ($FgType -in 'fsr', 'fsr4' -and $FrameGen -and $timesWanted -gt 2) {
    $timesWanted = 2
    Write-Host 'FSR: 2X MAX (capped from higher frame generation multiplier).'
}
if ($menu['VICTORY_MENU_FPS'] -match '^\d+$' -and [int]$menu['VICTORY_MENU_FPS'] -ge 1 -and [int]$menu['VICTORY_MENU_FPS'] -le 1000) { $fpsWanted = [int]$menu['VICTORY_MENU_FPS'] }
$settings = @{
    # Submission and copy machinery
    VICTORY_THIN = '1'; VICTORY_JOIN_PARTS = '8'; VICTORY_RELAY = '2'; VICTORY_RELAY_COPY = '1'; VICTORY_WIDE_BACK = '1'
    VICTORY_CARD_REHASH_RUNS = '1'; VICTORY_JOIN_COPIES = '1'; VICTORY_CARD_STEPS = '2'
    # The card kept awake: off (VICTORY_AB in one mode 3 run, 8 s turns, off / on: 30.0 / 27.9 fps, every on turn
    # slower than both off turns beside it, spread between turns 1.75; submit thread worked 32.7 / 36.0 ms)
    VICTORY_CARD_AWAKE = '0'
    VICTORY_CARD_BUFFERS_MIN_KB = '64'; VICTORY_INDIRECT_WINDOW = '1'; VICTORY_INDIRECT_BATCH = '2'
    VICTORY_UPLOAD_AHEAD = '1'; VICTORY_SHOW_AFTER = '1'; VICTORY_MAP_THREADS = '1'
    # VICTORY_SLOTS_TOGETHER: on since v1.6 (below). Within the spread of VICTORY_AB runs, left off:
    # VICTORY_CARD_IN_SEND 33.9 / 33.7, VICTORY_GUARD_WORDS 32.7 / 32.5, VICTORY_FRONT_SIFT and VICTORY_FLUSH_SIFT
    # 33.7 / 33.3 / 33.5 / both 33.5.
    # Shader writes into big write-combined copies stay on the card (-5 ms a frame)
    VICTORY_WC_NO_BACK = '1'; VICTORY_WC_NO_BACK_MIN_KB = '1024'
    # The title's page-mapping copies kept without Windows views (no cutscene freezes at scene cuts)
    VICTORY_SOFT_VIEWS = 'copies'
    # Textures: pool with no blocks made ahead, 32 ms a pass, no catch-up, levels not on demand (sharp)
    VICTORY_TEXTURE_POOL = '1'; VICTORY_RIPE_BLOCKS = '0'; VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_TEXTURE_CATCHUP = '0'
    VICTORY_TEXTURE_STAGE_MS = '32'; VICTORY_LEVELS_ON_DEMAND = '0'
    VICTORY_PRELUDE_UPLOADS = '1'; VICTORY_SHOW_NEW_LATER = '1'; VICTORY_POOL_SMALL = '1'; VICTORY_TABLED_REREAD = '1'
    VICTORY_QUEUE_HOST_TEXTURES = '0'
    # Descriptor heaps' records
    VICTORY_HEAP_SYNC_FIRST = '1'; VICTORY_SYNC_IN_PLACE = '1'; VICTORY_SPANS_QUICK = '1'; VICTORY_SYNC_FINE = '1'
    VICTORY_HEAP_SYNC_AT_SUBMIT = '1'
    # On upstream's recorded walk (d7c2d8a7), 262,144 dynamic slots dropped up to 1,900 draws in
    # 5 s; 393,216 dropped none. A capped heap leaves 606,783 view slots for the title, down from 737,855.
    VICTORY_DYNAMIC_SLOTS = '393216'
    # Light without the title's ray tracing: an estimate of indirect light (specular off, matching rt-tester-6)
    VICTORY_AMBIENT = '0.8'; VICTORY_AMBIENT_AIR = '1.5'; VICTORY_AMBIENT_SPECULAR = '0'
    # Pixel programs keep the console's early depth test
    VICTORY_EARLY_DEPTH = '1'
    # Skip face-relocation and heat-haze by default; PLAY_FACES_FIX enables the Wave32 face-relocation path.
    # Left out: the face-relocation compute and the heat-haze pass
    VICTORY_LEAVE_OUT = '02384a60fda6f2d0,731a39171b568298'
    # Pipelines the title makes are written down, so `victory warm` can make them ahead
    VICTORY_PIPELINE_BOOK = '1'
    # Pipelines the library cannot hold are made again every start: 12 makers at normal priority and no slow limit
    # finish them before the world (38-46 s, not 170 s). Intro cutscene 18.5 -> 26-27 FPS, no half-second stalls.
    # The wait stays at 500 ms: at 50 ms a pass a face needs is dropped.
    VICTORY_PIPELINE_LOWEST = '0'; VICTORY_PIPELINE_WORKERS = '12'; VICTORY_PIPELINE_SLOW = '0'
    # Slot eviction off: its walk over every texture was the texture part of a 26-57 ms sweep on the
    # submit thread about once a second, and this base has the lock-order inversion (texture registry
    # against a slot's stripe) that upstream fixed in cf338eab. With the next line, RTX 4070 12 GB,
    # Series S, standing in the cell: frames over 50 ms a minute 36, 4, 1.5 against 66, 48, 42 (three
    # pairs of runs), the sweep's mean 13-14 ms against 35 ms, fps rendered the same.
    VICTORY_SLOT_EVICT = '0'
    # The idle texture sweep by the card's need, not by the host rule: the card at 8.6-9.0 GB of a
    # 10.5 GB budget and never over (with the host rule 10.4-10.7 GB, over for 1-8 s in a camera turn),
    # the process flat at 24.6 GB private over 8 minutes against 26.8-27.0 GB. In 11 minutes of play
    # no "Exceeded VRAM budget" warning from Streamline (7,616 in the 10 minutes played before).
    VICTORY_HOST_TEXTURE_SWEEP = '0'
    # Memory stack (skornuta): old allocators taken anew, small buffers packed
    VICTORY_ALLOCATOR_TRIM = '1'
    VICTORY_BUDGET_PACK = '1'
    # The first stable version (30 Nov): an R32_UINT alias of an R9G9B9E5 texture copied in one copy, not two
    # through a buffer (upstream 1ef976c3; 59 of 59 alias views of the cell run and of the owner's play are such).
    VICTORY_ALIAS_DIRECT = '1'
    # Windows the CPU fills put in card memory it maps (up to 1 GB) gave about +1.4 fps standing in the cell,
    # but they come on top of the card room the windows already have, about 0.4-0.8 GB at the peak, and the
    # 12 GB card sits that close to its budget: in one of four runs (card-wbar1t, 30 Nov 06:30) card memory went
    # past the budget while the world loaded and DLSS frame generation showed no frame for the rest of the run
    # (about 31 fps shown in place of 62). Off until the windows give up the same room elsewhere.
    VICTORY_WINDOWS_BAR_MB = '0'
    # The list of pipelines to make at load is saved every 60 s in a file of its own, so a crash or a forced
    # close no longer loses up to ten minutes of it. On the owner's save (30 Nov; a cutscene's camera cuts) one
    # minute made 16 pipelines on first sight instead of 62 and waited 66 ms for them instead of 861.
    VICTORY_EARLY_SAVE_S = '60'
    # v1.3: the next submission is prepared while the last is sent, on a thread of its own ('0' turns it off). Heavy
    # test scene: frame median 36.1 -> 33.7 and 35.1 -> 35.0 ms; with the striped lock fps 29.1 -> 30.4, > 50 ms 43 -> 29.
    VICTORY_SUBMIT_SPLIT = '1'
    # v1.3: the guards' lock in stripes ('0' turns it off): heavy test scene, frame median -3.0 / -2.1 / +0.1 ms in
    # three pairs; on the boat cutscene the refresh -0.6 / -0.9 ms.
    VICTORY_GUARDS_SHARD = '1'
    # v1.4: a guarded texture is hashed at most once a frame while nothing tells of a write to it ('0' turns it off).
    # Heavy test scene, two pairs: texture hashing 3.48 -> 2.01 ms, refresh flush -0.53 ms, preparing -0.8 ms; boat
    # cutscene with the owner's settings, one pair: hashing 6.00 -> 2.65 ms, preparing -1.6 ms, frame median -1.1 ms;
    # no stale texture seen. The trade: one untold write to a texture that is not hot is found up to 8 frames later,
    # once per texture.
    VICTORY_HASH_ONCE = '1'
    # v1.5: card memory under a second user of the card. Small textures from a pool of their own (POOL_SMALL with
    # POOL_SMALL_APART above / here) and first uploads only while 512 MB of the budget stay free. With
    # 1280 MB of the card held by another program: "past budget" warnings 512 -> 0, seconds over budget 30 % -> 0 %,
    # longest frame 1,262 -> 253 ms, the card 1 GB lower, pictures sharp (one pair). Each '0' (or unset) turns it off.
    # v1.7.3: the host's spare buffers back to the exe's defaults (VICTORY_BUFFERS_AHEAD, VICTORY_EXACT_POOL_MB,
    # VICTORY_SEND_SPARE_MB unset, as in v1.4): with v1.5's caps a heavy scene's frames were less even.
    VICTORY_POOL_SMALL_APART = '1'
    VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB = '512'
    # v1.6: the slots of the card's steps written under one hold of the heaps' lock, what they showed before let go
    # together ('0' turns it off). Heavy test scene, VICTORY_AB in one run: the slots 0.254 -> 0.10-0.11 us a fill,
    # about 0.8 ms a frame of preparing; again 0.104 in a second run. (On fps it was inside the spread on 29 Nov.)
    VICTORY_SLOTS_TOGETHER = '1'
    # v1.9: frame generation's rescue (VICTORY_FG_RESCUE) is in the exe, off; '1' turns it on.
    # v1.8.3: one Streamline frame token per title frame, shared by DLSS and frame generation ('0' turns it off).
    # Before, each asked with its own counter; every switch-on that entered the missing-tag mode had the two counters
    # 0 apart modulo 6 (Streamline keeps 6 frames), no clean one did. Test starts with it: 0 missing-tag lines.
    # v1.9.1: VICTORY_SL_ONE_TOKEN no longer set (off): in the owner's by-eye comparison of 2 Dec (window in front,
    # frame generation at 2x both times) play stuttered with it on and not with it off. '1' through -More turns it on.
    # v1.9.3: one Streamline token per frame again, with the simulation-start marker set where two counters set it
    # (VICTORY_SL_TOKEN_AHEAD, lead110): the old missing-tag clash, provoked on Streamline's ring of 32, gives no tag
    # line with it (24 without). It turns the one-token wiring on by itself, so VICTORY_SL_ONE_TOKEN stays unset.
    # '0' or unset: off. VICTORY_SL_DLSS_STEER, VICTORY_SL_SIM_AT_PRESENT and VICTORY_SL_GAP_START stay unset.
    # v1.9.4: VICTORY_SL_TOKEN_AHEAD no longer set: off since v1.9.4 by the owner's eye (2 Dec 07:05), so frame
    # generation is back to v1.9.2's two frame numbers. The code stays as an off switch; '1' through -More turns it on.
    # v1.8: a submission's one asking made first, what lands the direct way noted in the journal after its bytes are
    # in ('0' turns it off). Heavy test scene, separate runs: the asking 2.73-2.85 -> 2.37-2.49 ms a frame (-0.24 to
    # -0.42 in every window), nothing asked again after flights. VICTORY_ASK_AHEAD stays off.
    VICTORY_ASK_FIRST = '1'
    # v1.8.1: VICTORY_GPU_RO_SKIP (v1.8's read-only skip) is no longer set, so it is off: with it on the title drew a
    # palm tree where the shore's dead tree stands (one pair, on vs off), and a run with it had 1-4 s frames while the
    # PC paged hard. The code stays, off, for study ('1' through -More turns it on).
    # v1.8.2: the freeze when the world is entered. Upload buffers of our own made resident with their creation, not
    # waited for ('1' or unset waits, as before), and a submission's sends in reusable chunks ('0' or unset: off).
    # Boat cutscene, one pair (both on vs both off): the world-entry frame 2,626 -> 1,861 ms, its longest wait for new
    # memory 560 -> 11 ms; play the same within the spread (median 27.5 / 28.1 ms, longest 183 / 138 ms).
    VICTORY_WAIT_RESIDENT_UPLOADS = '0'
    VICTORY_SEND_CHUNKS = '1'
    # v1.8.2 marks trial: write marks. Translated shaders mark the pieces their buffer stores touch, and the compare
    # after a submission looks only at marked pieces ('0' or unset: off, as before; a new shader key). Honour lets the
    # compare skip pieces the marks say are unchanged ('0' or unset: every declared range compared).
    VICTORY_WRITE_MARKS = '1'
    VICTORY_MARKS_HONOUR = '1'
    # v1.8.3: where the card and the title both wrote the same bytes since the last landing, the title's bytes are
    # kept when the card's copy lands (VICTORY_LAND_TITLE_WINS; '0' or unset: the card's, as before).
    # v2.3: OFF. With it on, landing pushed the title's bytes back over the card's (GPU skinning output) while
    # later frames were in flight: black / torn skinned meshes (owner's PC, 5 Dec; tester 7B/4B bisect).
    VICTORY_LAND_TITLE_WINS = '0'
    # v2.3: GPU-written card buffers (skinned vertices) take exact dword-diff uploads, never blind copies or whole
    # pages over the GPU's output, plus the HW RT refit/TLAS ordering fixes: the black / torn character flicker.
    VICTORY_SKIN_ORDER = '1'
    # v2.3: card buffers by owner (Larp-style): GPU-only buffers skip write-back, refresh and watch; CPU-only
    # buffers go up one way; only shared ones merge (owner's PC, 5 Dec: 82% of card copy traffic skipped).
    VICTORY_CARD_OWNER = '1'
    # v1.8.3: title memory read-only for the card left out of the planner's read test for fills only, still compared
    # and merged; the first difference found there turns it off for the run ('0' turns it off). In-run A/B: planning
    # -36 %, 0 differences in 3 runs, pictures the same.
    VICTORY_GPU_RO_PLAN = '1'
    # v1.9: the picture fixes ('-NoPictureFixes' leaves the fixes unset). Rays miss every node while the structure
    # builder is off (VICTORY_BVH_MISS: no garbage light from unbuilt structures, purple/magenta plants); NaN and
    # infinity in written colours become 0 (VICTORY_NAN_SCRUB: no black blobs spread by blur and the temporal
    # upscaler); and with the misses, shadow rays answered as occluded (VICTORY_BVH_MISS_SHADE: no regular grid of
    # white dots in shade). All three are keys of the shader cache.
    VICTORY_BVH_MISS = '1'
    VICTORY_NAN_SCRUB = '1'
    # The two near-terrain layers use infinity for a saturated colour channel.
    VICTORY_NAN_SCRUB_ONE = '7684dd778f02c82f,768b3b09838ccf17'
    VICTORY_NAN_SCRUB_ONE_AS = 'finite'
    VICTORY_BVH_MISS_SHADE = '1'
    # v1.9.1: VICTORY_KEEP_SHOWN unset again (kept unchecked, as before v1.9). With 'checked' a moved slot showed the
    # neutral texture about 250 times a second in v1.9's check runs, where earlier versions kept the old texture until
    # the upload landed. 'checked' through -More is still available (after upstream 4e77a5c5 by 101Leafy).
    # v1.9: four DirectStorage workers at normal priority (unset: one per processor off the frame's half, below
    # normal; after upstream PR #4639 by thatblend). Two pairs on the boat: the camera spin had fewer frames over
    # 50 ms with it in both (91 vs 108, 54 vs 136).
    VICTORY_DSTORAGE_WORKERS = '4'
    VICTORY_DSTORAGE_PRIORITY = '0'
    # v1.9: indirect argument and count ranges kept inside the buffers the call names, and the indirect window never
    # clamping records past that end (from upstream #1321; '0' turns it off, as before). A call past its buffer's end
    # is dropped instead of reading what lies after it.
    VICTORY_INDIRECT_RANGE = '1'
    # v1.9.1: a draw whose pipeline is still being made waits only in the first frame it is asked for, then is dropped
    # until the pipeline is there (VICTORY_PIPELINE_WAIT_ONCE), and that wait is at most 33 ms a frame
    # (VICTORY_PIPELINE_WAIT_MS; the exe's default is 500): no more frames of half a second, every frame, while a
    # pipeline is made on a small library. Unset both (or '0' / '500' through -More) for the exe's defaults.
    VICTORY_PIPELINE_WAIT_ONCE = '1'
    VICTORY_PIPELINE_WAIT_MS = '33'
    # v1.9.2: the trees' culling programs translated as the title means them (VICTORY_TREE_CULL, after upstream
    # 24556e2b5): palms and mangroves that were missing are drawn. A new shader key: one re-translation at the first
    # start (~1 min). Outdoor cutscenes cost a little more (30.1 vs 32.0 frames a second, +205 MB card memory); play
    # the same. '0' turns it off.
    VICTORY_TREE_CULL = '1'
    # v1.9.7: the water's tile classification and the light probes' variance filter translated (VICTORY_LDS_PROOFS,
    # after upstream 82221d1ac, PR #1773): before, they were refused on this card and their dispatches dropped. An
    # exact proof, no barriers. A new shader key: one re-translation at the first start. '0' turns it off.
    VICTORY_LDS_PROOFS = '1'
    VICTORY_FILE_BUFFERED = '1'
    VICTORY_COMPARE_ROOM_KB = '1024'
    VICTORY_WATCH_SKIP_REFUSED = '1'
    # v1.9.9: start the virtual texture writer pipeline at creation and wait at first use if it is still compiling.
    # This keeps its page draw from being dropped. '0' turns it off.
    VICTORY_VT_WRITE_WAIT = '1'
    # Keep the original remap waits and record the cost of long frames.
    VICTORY_REMAP_WAIT_TOUCHING = 'count'
    VICTORY_LONG_FRAME_LINES = '1'
    # v1.9.7: the in-scattering pass (731a39171b568298, left out above through VICTORY_LEAVE_OUT) runs while the camera is
    # under water only (VICTORY_SCATTER_UNDER_WATER): without it the water was almost black there. Above water as before.
    # Nothing when the pass is not left out (the F1 menu's RUN). Anything but '1' turns it off.
    VICTORY_SCATTER_UNDER_WATER = '1'
    # v1.9.4: the game window's focus state is the system's foreground window (VICTORY_FOCUS_REAL, lead110), read at each
    # focus message and checked once a second: the log's focus lines are true from the window's start (a window activated
    # inside its own thread while another program keeps the foreground was said to have "gained" it), and they, the
    # caption and the "frame generation paused" notice name the program in front (its file name and its window's class,
    # never a window's title). Input and the notice's rule as before. '0' turns it off.
    VICTORY_FOCUS_REAL = '1'
    # v1.9.4: the game window brought in front once at its start (VICTORY_FRONT_AT_START, lead110) when the launch's
    # console, a terminal, the desktop, the taskbar or no window is in front: the one in front as the game started, or any
    # of them with no keyboard or mouse input since (after an F1 restart); never from another program. Started behind the
    # console, frame generation showed no frame of its own until a click. '0' turns it off.
    VICTORY_FRONT_AT_START = '1'
    # A preload (-Preload, F1's PRELOAD SHADERS) builds only the pipelines earlier runs drew with into the driver's
    # cache, not all ~88k known ones: minutes instead of half an hour after a shader change. '0' for all.
    VICTORY_PRELOAD_USED = '1'
    # v2.2: shaders checked before each start (apps\victory\src\play.rs auto_preload). The run writes what its shaders
    # were made for (translator and its switches, card, driver) beside the pipeline library; when that, or this
    # victory.exe, differs from what the last finished preload prepared, the next start first rebuilds the pipelines
    # earlier runs drew with (`victory preload --used --auto`), so a new build or driver does not stutter in the world.
    # Stopped half way, it runs again at the next start. '0' turns it off.
    VICTORY_PRELOAD_AUTO = '1'
    # v2.1: the changes that passed on 3-4 Dec (RTX 4070 12 GB, 31 GB RAM, mode 3; BOAT and HEAVY against the load
    # baselines). Each one off with NAME=0 in victory-settings.txt (an empty value also unsets it).
    # Title threads capped at normal priority, audio's time critical kept (Darner PR #199): 2 runs, BOAT turn 28.6 -> 31.3 / 33.3 fps, turn frames > 50 ms 28 -> 6 / 1, HEAVY +1-4 %, no audio warnings. Its 0 is the cap: 'off' or an empty value turns it off.
    VICTORY_TITLE_PRIORITY_MAX = '0'
    # The once-a-second sweep on its own thread: submit-thread sweep 1,243 -> 274 ms a run (longest 60 -> 0.46 ms); HEAVY turn frames > 50 ms 7 -> 0, BOAT 28 -> 9.
    VICTORY_SWEEP_OFF_THREAD = '1'
    # Slot eviction's VRAM line counted as room() counts it (#3829); fired live in both dsweep runs. Acts only with VICTORY_SLOT_EVICT=1 (off above).
    VICTORY_SLOT_EVICT_KEPT = '1'
    # Slot eviction's 33-49 ms texture scan off the submit thread, cycle-free locks; 0 errors, shots clean. Acts only with VICTORY_SLOT_EVICT=1 (off above).
    VICTORY_SLOT_EVICT_ASIDE = '1'
    # Unchanged table entries not looked up again: HEAVY descriptor lookups 80,095 -> 57,568 a frame (-28 %), fps the same, shots identical.
    VICTORY_TABLE_SAME = '1'
    # Graphics root arguments the list already holds not set again: 359-439 calls a frame skipped (HEAVY), draw workers -4.5 ms a frame summed.
    VICTORY_ROOT_ARG_SKIP = '1'
    # A title copy flushes only the refreshes it writes over: HEAVY flushes 31.6 -> 20.0 a frame (-37 %), submit list steps -0.6 ms; BOAT shots clean.
    VICTORY_SCOPED_WRITES = '1'
    # Retired descriptor resources collected in batches: list-worker cycles -4.2 to -4.4 % (~51,000 locks a frame gone), BOAT turn 30.6-31.5 -> 32.3-32.7 fps.
    VICTORY_RETIRE_BATCH = '1'
    # Write-watch asks with a 256 KiB gap: helper CPU -16.8 %, submit asking 2.2 -> 1.8 ms, 1,390 -> 1,020 MB scanned a frame (HEAVY).
    VICTORY_WATCH_FEW = '1'
    # The memory five below (ram16b step 2, all five on; 2 HEAVY runs): peak private 25.7 -> 23.4 / 23.1 GB, median free RAM 1.3 -> 3.3 / 3.8 GB, fps the same.
    # Windows of 4 MiB or less in buffers of their own, not 64 MiB shared blocks (with the four below: the RAM saving above).
    VICTORY_WINDOWS_UNPOOLED = '1'
    # Windows of asks with a length cut on a 1 MiB grid, not 4 MiB (with the others: the RAM saving above). '0' keeps 4 MiB.
    VICTORY_WINDOW_KB = '1024'
    # A root view's window begins at its ask, not at the 4 MiB line below it (with the others: the RAM saving above).
    VICTORY_WINDOW_TAILS = '1'
    # Tail and fine-grid asks found under the read lock first (FoxHound c9d1c41; with the others: the RAM saving above).
    VICTORY_LOOSE_READ = '1'
    # Mesh streams end at the next live texture (FoxHound 0aab0c5; with the others: the RAM saving above).
    VICTORY_STREAM_BOUND = '1'
    # DirectStorage reads through worker buffers kept steady (Darner, ported by dfile/dfile3; spare memory capped and
    # shrunk when RAM runs low, STAGING_NEXT off): HEAVY 40.3 / 40.7 fps, turn frames > 50 ms 0, peak RAM as v2.1.
    VICTORY_DSTORAGE_BUFFERS = '1'
    VICTORY_DSTORAGE_STEADY = '1'
    # v2.2: the changes that passed on 4 Dec (same PC, BOAT and HEAVY against v2.1). Each one off with NAME=0 in
    # victory-settings.txt.
    # The texture pass's independent per-slot work spread over worker threads.
    VICTORY_TEXPAR = '1'
    # Dynamic descriptor references kept lock-free per list, retired in batches.
    VICTORY_KEEP_REF_LOCAL = '1'
    # Frames in flight paced so the submit thread no longer waits on the relay lock: HEAVY turn frames > 50 ms 7 -> 0,
    # longest 73 -> 30 ms.
    VICTORY_FLIGHT_PACE = '1'
    # v2.3: verified RT-OFF/shared picture, flicker, ambient, RAM, streaming, CPU, and latency fixes.
    # (VICTORY_SEND_MOST_MB=128 stays restricted to $ram16Auto / $ram16Settings to prevent 16-29 ms
    # relay landing stutters on >=24 GB PCs; VICTORY_UPLOAD_GUARD / VICTORY_PLACED_COPIED /
    # VICTORY_THIN_UPLOAD_ORDER stay opt-in via victory-settings.txt / -More so RT-ON avoids
    # SetPredication / batch-stall / twin-copy overhead; VICTORY_RAYMISS_KEEP=0 restores the
    # verified v2.2-rt-tester base FPS (-21% FPS when enabled); VICTORY_INDIRECT_POOL=1 cuts
    # indirect batch buffer allocs across Mode 3 and RT-ON; VICTORY_HW_RT /
    # VICTORY_PLACED_WAIT / VICTORY_PRESENT_OVERLAP stay unset.)
    VICTORY_DLSSG_FIX_CONSTANTS = '1'
    VICTORY_PARTLY_CLAMP = '1'
    VICTORY_NEUTRAL_ALL_KINDS = '1'
    VICTORY_AMBIENT_FILTER = '2'
    VICTORY_STATE_SYNC_FIX = '1'
    VICTORY_SPLIT_HEAP_SYNC = '1'
    VICTORY_DESC_DEFER_CLEAR = '1'
    VICTORY_KEEP_SHOWN_SAFE = '1'
    VICTORY_DESC_PAGE_BOUNDARY = '1'
    VICTORY_TEX_SLOT_SAFE = '1'
    VICTORY_AHEAD_FINISH_SAFE = '1'
    VICTORY_TEXPAR_BATCH_SAFE = '1'
    VICTORY_ALIAS_CACHE_SAFE = '1'
    VICTORY_RES_RETRY_TRANSIENT = '1'
    VICTORY_AMBIENT_FAST = '1'
    VICTORY_AMBIENT_HOLD = '0.6'
    VICTORY_AMBIENT_GUARD = '1'
    VICTORY_AMBIENT_AIR_ROOM = '1'
    VICTORY_VEHICLE_STREAM_SAFE = '1'
    VICTORY_RESIDENT_FAST = '1'
    VICTORY_CACHE_DIET = '1'
    VICTORY_NO_MIRROR = '1'
    VICTORY_TEX_COPIES_RELEASE = '1'
    VICTORY_TEXTURE_SUPERSEDED = '1'
    VICTORY_LIST_FAST_V2 = '1'
    VICTORY_REFRESH_FAST = '1'
    VICTORY_SUBMIT_STEPS_FAST = '1'
    VICTORY_WIDE_FAST = '1'
    VICTORY_RELAY_HITCH_FIX = '1'
    VICTORY_INPUT_FAST = '1'
    VICTORY_SUBMIT_HOTPATH_V2 = '1'
    VICTORY_LIST_WORKERS_SMART = '1'
    VICTORY_HLE_FAST = '1'
    VICTORY_TEX_SIMD_FAST = '1'
    VICTORY_WC_STREAM_FAST = '1'
    VICTORY_SENDER_FAST = '1'
    VICTORY_COMPARE_FETCH_FAST = '1'
    VICTORY_REMAP_FAST = '1'
    VICTORY_WATCH_ASK_FAST = '1'
    VICTORY_PM4_FAST = '1'
    VICTORY_PSO_LOOKUP_FAST = '1'
    VICTORY_INDIRECT_HEAP_FAST = '1'
    VICTORY_DESC_SLOT_FAST = '1'
    VICTORY_REFLEX_BOOST = '1'
    VICTORY_ALIAS_CAST = '1'
    VICTORY_CLAMP_AHEAD = '1'
    VICTORY_INDOOR_BLOOM_FIX = '1'
    VICTORY_HYBRID_PCORE = '1'
    VICTORY_X3D_CCD_PIN = '1'
    VICTORY_SLOT_EVICT_ON_FULL = '1'
    VICTORY_INDIRECT_POOL = '1'
    VICTORY_RAYMISS_KEEP = '0'
    # v2.3: verified RT-ON-only switches (zero effect when VICTORY_HW_RT is unset/0).
    VICTORY_RT_SHADOW_FIX = '1'
    VICTORY_HWRT_MIN_T = '1'
    VICTORY_HW_RT_FAST_LOAD = '1'
    VICTORY_HW_RT_SKIN_SYNC = '1'
    VICTORY_HW_RT_EVICT_SAFE = '1'
    VICTORY_HW_RT_PERF = '1'
    VICTORY_REFLECT_SHADERS = 'rt'
    VICTORY_EXACT64 = 'rt'
}
# The 8 GB profile: switches that go over the ones above on a card with less than $card8BelowMB MB of its own
# (dedicated) memory (the limit is in scripts\launch-checks.ps1), or with -Card8GB. What the F1 menu saved and -More
# still go over these. The same table is CARD8 in apps\victory\src\play.rs (a test there reads this file: one
# NAME = 'value' a line).
$card8 = [ordered]@{
    # v1.9.5, the low spec mode: textures get at most 80 % of the card's budget (never raised above a
    # tighter setting such as 4x MFG's 74 %), memory windows stay in system memory, and v2.3's VRAM-tight
    # suite cuts ~450-750 MiB of non-texture/empty-heap VRAM waste with zero texture-quality loss.
    VICTORY_TEXTURE_ROOM_PERCENT = '80'
    VICTORY_WINDOWS_BAR_MB = '0'
    VICTORY_VRAM_TIGHT = '1'
}
# Auto-16GB RAM savings: switches layered on top of $settings on PCs with less than $ram16BelowMB MB (20 GiB)
# of physical RAM, or with -Ram16GB (-NoRam16GB turns them off). Includes 128 MiB upload slicing
# (VICTORY_SEND_MOST_MB=128), kept off on >=20 GiB PCs so BOAT turns stay free of relay landing stutters.
# What victory-settings.txt (including NAME=0) and -More set still win over these. The same table is
# RAM16_AUTO in apps\victory\src\play.rs (a test there reads this file: one NAME = 'value' a line).
$ram16Auto = [ordered]@{
    VICTORY_NO_MIRROR = '1'
    VICTORY_TEX_COPIES_RELEASE = '1'
    VICTORY_TEXTURE_SUPERSEDED = '1'
    VICTORY_SEND_MOST_MB = '128'
}
# The 16 GB RAM profile (Mode 16 / ram16): off by default; turned on by -Ram16 (PLAY_16GB.cmd) or
# VICTORY_RAM16_PROFILE=1 in victory-settings.txt / env. Common RAM/VRAM caps here; GPU-VRAM-aware and
# FG-aware texture room / keep-free / BAR window placement are applied by Set-Ram16Settings.
# VICTORY_DSTORAGE_STAGING_MB is intentionally left unset so VICTORY_DSTORAGE_BUFFERS=1 keeps its
# 250 ms adaptive pressure staging (256 -> 64 -> 32 MiB). The same base table is RAM16_PROFILE in
# apps\victory\src\play.rs (a test there reads this file: one NAME = 'value' a line).
$ram16Settings = [ordered]@{
    VICTORY_PIPELINE_WORKERS = '6'
    VICTORY_ALLOCATOR_TRIM = '1'
    VICTORY_ALLOCATOR_TRIM_S = '15'
    # 128 MiB upload slicing + idle L0 Shared GPU memory pool caps on 16 GB RAM: send spares
    # (768 -> 128 MB, matching 4x 32 MB chunks), exact buffer pool (256 -> 64 MB), upload/shared
    # copy-source spare pool (1024x2 -> 128 MB), and VRAM-tight non-texture cuts.
    VICTORY_SEND_MOST_MB = '128'
    VICTORY_SEND_SPARE_MB = '128'
    VICTORY_EXACT_POOL_MB = '64'
    VICTORY_UPLOAD_POOL_MB = '128'
    VICTORY_VRAM_TIGHT = '1'
}
# The card the game will take: the one the menu file names, else -More, else this window (VICTORY_ADAPTER, kept
# for the game below).
$adapter = if ($menu['VICTORY_ADAPTER']) { $menu['VICTORY_ADAPTER'] } elseif ($More.VICTORY_ADAPTER) { $More.VICTORY_ADAPTER } else { $env:VICTORY_ADAPTER }
$selectedCard = if ($checks -and (Get-Command Get-SelectedCard -ErrorAction SilentlyContinue)) { Get-SelectedCard $adapter } else { $null }
$gpuName = if ($selectedCard) { [string]$selectedCard.Name } elseif ($checks) { Get-CardOwnMB $adapter -NameOnly } else { '' }
$noDlss = $checks -and (Test-CardWithoutDlss $gpuName)
$amdCard = $checks -and (Test-AmdCard $gpuName)
$amdFsr4 = $checks -and (Test-AmdFsr4Card $gpuName)
$vfgDir = if ($checks) { Get-VfgDir $repo } elseif ($env:VICTORY_VFG_RUNTIME) { $env:VICTORY_VFG_RUNTIME } else { Join-Path $repo 'nvidia-sdk\vfg' }
$hasVfgFiles = if ($checks) { Test-VfgFiles $vfgDir } else { Test-Path -LiteralPath (Join-Path $vfgDir 'NVVideoEffects.dll') -PathType Leaf }
$fgAsked = $FrameGen -or ($FrameGenReady -and -not $NoFrameGenReady)
# `auto` probes DLSS Frame Generation (RTX 40/50, or RTX 20/30 with user-modified NVIDIA SDK DLLs / MFG Unlocker)
# and falls back to native AMD FSR 3 on stock RTX 20/30. On AMD RDNA 2/3/3.5/4 cards, `auto` and `fsr` upgrade
# to AMD PC FidelityFX FSR 4/3.1 (`fsr4`). NVIDIA VFG only ships Ada/Blackwell models, so `auto` never hijacks
# RTX 20/30 to VFG; explicit `-FgType vfg` / F1 stays available.
$effectiveFgType = if ($amdFsr4 -and $FgType -in 'auto', 'fsr') { 'fsr4' } else { $FgType }
if ($amdFsr4 -and $FgType -eq 'fsr') {
    Write-Host 'AMD card: FSR 3 frame generation needs DLSS, which AMD cards do not have; FSR 4 is used.'
}
$pcFsr = $effectiveFgType -eq 'fsr4'
if ($pcFsr -and $FrameGen -and $timesWanted -gt 2) {
    $timesWanted = 2
    Write-Host 'FSR: 2X MAX (capped from higher frame generation multiplier).'
}
if ($checks) {
    $fx = Get-FsrDir $repo -IncludeUpscaler:$pcFsr
    if ($noDlss -or $pcFsr -or ($effectiveFgType -ne 'vfg' -and ($FrameGen -or $FrameGenReady))) { Initialize-FsrFiles $gpuName $effectiveFgType $fx }
}
if ($amdCard -and -not $env:VICTORY_AMD_SIZE_HANDLE) { $settings.VICTORY_AMD_SIZE_HANDLE = '1' }
if ($noDlss -and -not $pcFsr) {
    if ($reportDetails) { $launchReasons += 'Card without DLSS: Series S upscaling, frame generation off.' }
    if (-not $SeriesS) { Write-Host 'Series X modes 1, 2, 4 and 6 need DLSS. Switching this run to Series S.' }
    Write-Host "$gpuName uses the game's Series S upscaling. DLSS and frame generation are off."
    $SeriesS = $true
    $Dlss = 'off'
    $FrameGen = $false
    $FrameGenReady = $false
    $fgAsked = $false
}
if (-not $SeriesS) {
    if ($Res -eq '1440') { $settings.VICTORY_NATIVE_1440P = '1' }
    elseif ($Res -eq '1080to1440') { $settings.VICTORY_RENDER_1080P = '1' }
}
if ($pcFsr) {
    if (-not $checks) {
        $fx = if ($env:VICTORY_FIDELITYFX_DIR) { $env:VICTORY_FIDELITYFX_DIR } else { Join-Path $repo 'amd-sdk\FidelityFX\bin' }
    }
    if (Test-Path -LiteralPath $fx) { $fx = (Resolve-Path -LiteralPath $fx).ProviderPath }
    $settings.VICTORY_PC_FSR = '1'; $settings.VICTORY_FIDELITYFX_DIR = $fx
    $settings.VICTORY_DLSS_MODE = if ($Dlss -eq 'off') { 'quality' } else { $Dlss }
    if (-not (Test-Path (Join-Path $fx 'amd_fidelityfx_upscaler_dx12.dll'))) {
        if ($reportDetails) { $launchReasons += 'AMD FidelityFX PC upscaler DLL missing.' }
        Write-Host "No AMD FidelityFX upscaler DLL in ${fx}: Get-AMD-FSR.cmd in the repository's folder fetches it from AMD"
        Write-Host '(about 85 MB, once, with both the FSR 3.1 / FSR 4 upscaler and FSR 3 / FSR 4 frame generation).'
    }
}
if (-not $pcFsr -and $Dlss -ne 'off') {
    # NVIDIA's files: where VICTORY_STREAMLINE_DIR says (victory-settings.txt, -More, or env), else where Get-NVIDIA-DLSS.cmd puts them.
    $sl = if ($menu['VICTORY_STREAMLINE_DIR']) { $menu['VICTORY_STREAMLINE_DIR'] } elseif ($More -and $More['VICTORY_STREAMLINE_DIR']) { $More['VICTORY_STREAMLINE_DIR'] } elseif ($env:VICTORY_STREAMLINE_DIR) { $env:VICTORY_STREAMLINE_DIR } else { Join-Path $repo 'nvidia-sdk\Streamline\bin\x64' }
    if (Test-Path (Join-Path $sl 'sl.interposer.dll')) {
        # Absolute: the title is started from the repository's folder, where a relative path is not found.
        $sl = (Resolve-Path -LiteralPath $sl).ProviderPath
        $settings.VICTORY_DLSS = '1'; $settings.VICTORY_DLSS_MODE = $Dlss; $settings.VICTORY_STREAMLINE_DIR = $sl
        # Upscalings DLSS answers "out of VRAM" (a warning; 0-214 a run in mode 3) kept, not thrown away for a stale frame
        $settings.VICTORY_DLSS_VRAM_WARNING_KEPT = '1'
        if ($effectiveFgType -ne 'vfg') {
            if ($FrameGen) { $settings.VICTORY_FRAMEGEN = '1'; $settings.VICTORY_FRAMEGEN_X = [string]$timesWanted }
            elseif ($FrameGenReady -and -not $NoFrameGenReady) { $settings.VICTORY_FRAMEGEN = '1'; $settings.VICTORY_FRAMEGEN_X = '0' }   # ready, off
        }
        # Frame generation takes 1.5 to 2 GB of the card's memory, which the layer otherwise fills with textures up
        # to nine tenths of its budget (on a 12 GB card it then ran out: no generated frames). On from the start, it
        # is left a fifth of the budget; ready but off, a little less is held back.
        # With the idle sweep by the card's need (VICTORY_HOST_TEXTURE_SWEEP=0, above) 2x needs only a tenth: at 80
        # the card held 2.9-3.1 GB of textures and left 1 to 1.8 GB of its budget unused (the owner: "textures a
        # bit off"); at 90 it holds 3.9-4.2 GB, stays 1 GB under a 10.6 GB budget over 7 minutes (RTX 4070 12 GB,
        # Series S, his save), 2.00 frames shown per rendered throughout, fps and long frames the same.
        if ($settings.VICTORY_FRAMEGEN -eq '1') {
            # Frame generation kept on while a movie plays inside an upscaled scene: without it mode 3 had 0 presents
            # of the world with frame generation (an in-world movie kept it shut); with it 2x, 62-66 fps shown.
            $settings.VICTORY_MOVIE_GATE_SCENE = '1'
            $settings.VICTORY_TEXTURE_ROOM_PERCENT = if ($FrameGen -and $timesWanted -gt 2) { '74' } elseif ($FrameGen) { '90' } else { '86' }
            $settings.VICTORY_FRAMEGEN_ROOM_RESERVE = '1'
        }
    } else {
        if ($reportDetails) { $launchReasons += 'Missing NVIDIA files: running without DLSS and frame generation.' }
        Write-Host "No NVIDIA files in ${sl}: running without DLSS and frame generation. Get-NVIDIA-DLSS.cmd in the"
        Write-Host "repository folder fetches them from NVIDIA once (about 70 MB); VICTORY_STREAMLINE_DIR names another folder."
    }
}
# AMD FSR 3 / FSR 4 frame generation: made ready as DLSS Frame Generation is (on, or ready and off for the F1 menu).
# auto: DLSS Frame Generation where it runs, else FSR 3 (NVIDIA RTX 20/30) or FSR 4/3 with PC upscaler (AMD RDNA 2/3/3.5/4).
if ($effectiveFgType -in 'auto', 'fsr', 'fsr4' -and $fgAsked) {
    if (-not $checks) {
        $fx = if ($env:VICTORY_FIDELITYFX_DIR) { $env:VICTORY_FIDELITYFX_DIR } else { Join-Path $repo 'amd-sdk\FidelityFX\bin' }
    }
    if (Test-Path -LiteralPath $fx) { $fx = (Resolve-Path -LiteralPath $fx).ProviderPath }
    # Asked whatever is here: the layer checks the files and the card, and the start's notice (on the picture for
    # its first 30 s, and in this window) reports whether it runs.
    $settings.VICTORY_FSR_FRAMEGEN = if ($pcFsr) { '4' } else { '1' }; $settings.VICTORY_FIDELITYFX_DIR = $fx
    if (-not (Test-Path (Join-Path $fx 'amd_fidelityfx_framegeneration_dx12.dll'))) {
        if ($reportDetails) { $launchReasons += 'AMD FSR 3 / FSR 4 frame generation files missing.' }
        Write-Host "No AMD FSR files in ${fx}: Get-AMD-FSR.cmd in the repository's folder fetches them from AMD (about"
        Write-Host '85 MB, once, with both the FSR 3.1 / FSR 4 upscaler and FSR 3 / FSR 4 frame generation).'
    }
    if ($effectiveFgType -in 'fsr', 'fsr4') { $settings.Remove('VICTORY_FRAMEGEN') }
    if (-not $settings.VICTORY_FRAMEGEN_X) { $settings.VICTORY_FRAMEGEN_X = if ($FrameGen) { [string]$timesWanted } else { '0' } }
    if (-not $settings.VICTORY_TEXTURE_ROOM_PERCENT) {
        $settings.VICTORY_TEXTURE_ROOM_PERCENT = if ($FrameGen) { '80' } else { '86' }
        $settings.VICTORY_FRAMEGEN_ROOM_RESERVE = '1'
    }
}
if ($effectiveFgType -eq 'vfg') {
    $settings.Remove('VICTORY_FRAMEGEN')
    $settings.Remove('VICTORY_FRAMEGEN_X')
    $settings.Remove('VICTORY_FSR_FRAMEGEN')
    $settings.VICTORY_VFG_X = if ($FrameGen) { [string]$timesWanted } else { '0' }
    $settings.VICTORY_VFG_QUALITY = '1'
    if ($hasVfgFiles) {
        $settings.VICTORY_VFG_RUNTIME = (Resolve-Path -LiteralPath $vfgDir).ProviderPath
    } else {
        if ($reportDetails) { $launchReasons += 'NVIDIA VFG runtime files missing.' }
        Write-Host "No NVIDIA VFG runtime files in ${vfgDir}: Get-NVIDIA-VFG.cmd in the repository folder fetches"
        Write-Host 'official NVIDIA nvidia-vfx 0.2.0.0 runtime files (about 210 MB, once); VICTORY_VFG_RUNTIME names another folder.'
    }
}
if ($FixedStep) { $settings.VICTORY_FRAME_INTERVAL_US = [string][int][math]::Round(1000000 / $fpsWanted) }
elseif ($fpsWanted -ge 1000) {
    # No wait of ours, and the title told 59 (not its "no limit", which halves a per-frame scale of its own):
    # real speed from 15 to 59 rendered frames a second, measured 0.985x at 30-36.
    $settings.VICTORY_FRAME_INTERVAL_MS = '0'; $settings.VICTORY_TITLE_FPS = '59'
}
else { $settings.VICTORY_FRAME_INTERVAL_MS = ([math]::Round(1000 / $fpsWanted, 3)).ToString([Globalization.CultureInfo]::InvariantCulture) }
if ($NoPictureFixes) { foreach ($k in 'VICTORY_BVH_MISS', 'VICTORY_NAN_SCRUB', 'VICTORY_NAN_SCRUB_ONE', 'VICTORY_NAN_SCRUB_ONE_AS', 'VICTORY_BVH_MISS_SHADE') { $settings.Remove($k) } }
elseif ($PictureFixes) {
    $settings.VICTORY_BVH_MISS = '1'
    $settings.VICTORY_NAN_SCRUB = '1'
    $settings.VICTORY_NAN_SCRUB_ONE = '7684dd778f02c82f,768b3b09838ccf17'
    $settings.VICTORY_NAN_SCRUB_ONE_AS = 'finite'
    $settings.VICTORY_BVH_MISS_SHADE = '1'
}
if ($LowWaterLight) { $settings.VICTORY_WATER_LIGHT = '0' }
$cardMB = if ($NoCard8GB -or -not $checks) { [int64]0 } elseif ($selectedCard) { [int64]$selectedCard.DedicatedMB } else { Get-CardOwnMB $adapter }
$cardSmall = $cardMB -gt 0 -and $cardMB -lt $card8BelowMB
$card8On = -not $NoCard8GB -and ($Card8GB -or $cardSmall)
$card8How = if ($NoCard8GB) { '(-NoCard8GB)' } elseif ($Card8GB) { '(asked with -Card8GB)' } else { '(-NoCard8GB turns it off)' }
if ($card8On -and $card8.Count -eq 0) { $card8How += '; no switches in it yet' }
if ($card8On) { Set-Card8Settings $settings $card8 }
if ($ram16On) {
    $ram16FgOn = Test-Ram16FgOn $settings $noDlss $pcFsr
    Set-Ram16Settings $settings $ram16Settings $cardMB $card8On $ram16FgOn
    $ram16Room = if ($settings.VICTORY_TEXTURE_ROOM_PERCENT) { "$($settings.VICTORY_TEXTURE_ROOM_PERCENT)%" } else { 'auto' }
    Write-Host "The 16 GB RAM profile is on (Series S, adaptive VRAM/BAR balance: room=$ram16Room, bar=$($settings.VICTORY_WINDOWS_BAR_MB) MB, workers=$($settings.VICTORY_PIPELINE_WORKERS))."
    if ($reportDetails) { $launchReasons += '16 GB RAM profile on (-Ram16 / VICTORY_RAM16_PROFILE=1).' }
}
# Asked on a card not under the limit (or not read): said here; under it, the checks below say it.
if ($card8On -and -not $cardSmall) { Write-Host "The 8 GB profile is on $card8How." }
# The checks before the game loads (scripts\launch-checks.ps1): a line for each thing wrong, none when all is well.
$checkLines = @()
$checkRead = ''
$readings = $null
if ($checks) {
    $gameDir = try { Split-Path -Parent (Resolve-Path -LiteralPath $Exe -ErrorAction Stop).ProviderPath } catch { '' }
    $cacheNamed = if ($menu['VICTORY_CACHE_DIR']) { $menu['VICTORY_CACHE_DIR'] } elseif ($More.VICTORY_CACHE_DIR) { $More.VICTORY_CACHE_DIR } else { $env:VICTORY_CACHE_DIR }
    try {
        $readings = Get-LaunchReadings $gameDir (Get-CacheDir $cacheNamed $repo)
        $checkLines = @(Format-LaunchChecks $readings ($FrameGen -and $effectiveFgType -notin 'fsr', 'fsr4', 'vfg') $cardMB $card8On $card8How)
        # For the log: what was read (0 or empty: not read).
        $checkRead = 'ram_mb={0} commit_mb={1} card_mb={2} hags={3} battery={4} power_saver={5} cold={6}' -f $readings.RamMB, $readings.CommitMB, $cardMB, $readings.Hags, [int]$readings.OnBattery, [int]$readings.PowerSaver, $(if ($null -eq $readings.Cold) { '' } else { [int]$readings.Cold })
    }
    catch { }
}
# The pipeline library's folder (apps\victory\src\warm.rs folder(): the cache folder's 'pipelines'), for the shader check
# before the start. Unknown (no launch-checks.ps1): the check is left to victory.exe (`preload --used --auto`).
$libDir = $null
try {
    if ($checks) {
        if (-not $cacheNamed) { $cacheNamed = if ($menu['VICTORY_CACHE_DIR']) { $menu['VICTORY_CACHE_DIR'] } elseif ($More.VICTORY_CACHE_DIR) { $More.VICTORY_CACHE_DIR } else { $env:VICTORY_CACHE_DIR } }
        $cacheDir = Get-CacheDir $cacheNamed $repo
        if ($cacheDir) { $libDir = Join-Path $cacheDir 'pipelines' }
    }
} catch { }
Set-WindowsReadDefaults $settings ([Environment]::OSVersion.Version.Build)
$ram16LimitMB = if ($checks -and $ram16BelowMB -gt 0) { [int64]$ram16BelowMB } else { [int64]20480 }
$ramMB = if ($readings -and $readings.RamMB -gt 0) { [int64]$readings.RamMB } else { [int64]0 }
if (-not $ramMB -and -not $NoRam16GB) {
    try { $ramMB = [int64]([math]::Floor((Get-CimInstance Win32_ComputerSystem -OperationTimeoutSec 3 -ErrorAction Stop).TotalPhysicalMemory / 1MB)) } catch { }
}
$ramSmall = $ramMB -gt 0 -and $ramMB -lt $ram16LimitMB
$ram16AutoOn = -not $NoRam16GB -and ($Ram16GB -or $ramSmall)
$ram16AutoHow = if ($NoRam16GB) { '(-NoRam16GB)' } elseif ($Ram16GB) { '(asked with -Ram16GB)' } else { '(-NoRam16GB turns it off)' }
if ($ram16AutoOn) {
    foreach ($k in $ram16Auto.Keys) { $settings[$k] = $ram16Auto[$k] }
    Write-Host "Automatic 16 GB RAM savings are on $ram16AutoHow."
    if ($reportDetails) { $launchReasons += "Auto 16 GB RAM savings on $ram16AutoHow." }
}
$smallRamWindows = $false
$smallRamRequest = if ($menu.Contains('VICTORY_SMALL_RAM_WINDOWS')) { $menu['VICTORY_SMALL_RAM_WINDOWS'] } else { $env:VICTORY_SMALL_RAM_WINDOWS }
if ($checks -and -not $NoSmallRamWindows -and $smallRamRequest -eq '1') {
    $ramGiB = $readings.RamMB / 1024
    if (-not $ramGiB) {
        try { $ramGiB = (Get-CimInstance Win32_ComputerSystem -OperationTimeoutSec 3 -ErrorAction Stop).TotalPhysicalMemory / 1GB } catch { }
    }
    $smallRamWindows = Test-SmallRamWindows $ramGiB
    if ($smallRamWindows) {
        $settings.VICTORY_WINDOW_KB = '1024'
        $settings.VICTORY_WINDOW_TAILS = '1'
        # Without VICTORY_WINDOWS_UNPOOLED=1, <=4 MiB windows land in 64 MiB shared blocks and
        # fragment shared GPU RAM upward (shadow.rs:617). Pair with LOOSE_READ + STREAM_BOUND.
        $settings.VICTORY_WINDOWS_UNPOOLED = '1'
        $settings.VICTORY_LOOSE_READ = '1'
        $settings.VICTORY_STREAM_BOUND = '1'
    }
}
Join-Settings $settings $menu $More
Set-HwRtDefaults $settings $menu $More
# Mouse and keyboard (VICTORY_MNK=1, F1 > MOUSE AND KEYBOARD): mirror apps/victory/src/play.rs by
# pointing VICTORY_MNK_BINDINGS at bindings.ini (creating it with defaults on first use) when unset.
if ($settings['VICTORY_MNK'] -eq '1' -and -not $settings['VICTORY_MNK_BINDINGS']) {
    $mnkHome = if ($settings['VICTORY_HOME']) { $settings['VICTORY_HOME'] } elseif ($env:VICTORY_HOME) { $env:VICTORY_HOME } else { Join-Path $env:LOCALAPPDATA 'victory' }
    $mnkFile = Join-Path $mnkHome 'bindings.ini'
    if (-not (Test-Path -LiteralPath $mnkFile -PathType Leaf)) {
        try {
            New-Item -ItemType Directory -Force $mnkHome | Out-Null
            $repoBindings = Join-Path $repo 'bindings.ini'
            if (Test-Path -LiteralPath $repoBindings -PathType Leaf) {
                Copy-Item -LiteralPath $repoBindings -Destination $mnkFile -Force
            } else {
                $defaultBindings = @(
                    '# Edit while the game is closed, or save for your next launch.',
                    '# Multiple keys for one button are separated by commas. Mouse1 = left, Mouse2 = right.',
                    '# A-Z, 0-9, named keys below, or Windows virtual key codes such as 0xA2.',
                    '# Sensitivity is stick deflection per cursor pixel over an 8 ms polling interval.',
                    'Sensitivity = 0.135',
                    'MoveUp = W',
                    'MoveDown = S',
                    'MoveLeft = A',
                    'MoveRight = D',
                    'RT = Mouse1',
                    'LT = Mouse2',
                    'A = Shift, Enter',
                    'B = R, Backspace',
                    'X = Space',
                    'Y = F',
                    'LB = Tab',
                    'RB = Q',
                    'LS = Ctrl',
                    'RS = Mouse3',
                    'Menu = Esc',
                    'View = V',
                    'DpadUp = Up',
                    'DpadDown = Down',
                    'DpadLeft = Left',
                    'DpadRight = Right'
                ) -join "`r`n"
                [IO.File]::WriteAllText($mnkFile, ($defaultBindings + "`r`n"), (New-Object Text.UTF8Encoding($false)))
            }
        } catch { }
    }
    if (Test-Path -LiteralPath $mnkFile -PathType Leaf) {
        Write-Host "mouse/keyboard on: keys and sensitivity in $mnkFile"
        $settings['VICTORY_MNK_BINDINGS'] = $mnkFile
    }
}
# An explicit DLSS or FSR 3 choice must not be hijacked by a stale VICTORY_VFG_X left in victory-settings.txt
# (an explicit -More @{ VICTORY_VFG_X = '...' } override still wins).
if ($effectiveFgType -in 'dlss', 'fsr' -and -not ($More -and $More.ContainsKey('VICTORY_VFG_X'))) {
    $settings.Remove('VICTORY_VFG_X')
}
# MFG Unlocker (F1 > MFG UNLOCKER, opt-in): fetch if missing and pass VICTORY_MFG_UNLOCKER_DLL to `victory run`.
if ($settings.VICTORY_MFG_UNLOCKER -eq '1' -and $settings.VICTORY_DLSS -eq '1' -and -not $settings.VICTORY_MFG_UNLOCKER_DLL) {
    $mfgHome = if ($env:VICTORY_HOME) { $env:VICTORY_HOME } else { Join-Path $env:LOCALAPPDATA 'victory' }
    $mfgDir = Join-Path $mfgHome 'mfg-unlocker'
    $mfgDll = Join-Path $mfgDir 'MFGUnlocker.dll'
    if (-not (Test-Path -LiteralPath $mfgDll -PathType Leaf)) {
        $mfgScript = Join-Path $PSScriptRoot 'get-mfg-unlocker.ps1'
        if (Test-Path -LiteralPath $mfgScript -PathType Leaf) {
            Write-Host 'MFG UNLOCKER is on and not on this PC yet: downloading it.'
            try { & $mfgScript -To $mfgDir }
            catch { Write-Host "MFG Unlocker did not arrive ($($_.Exception.Message)): running without it." }
        }
    }
    if (Test-Path -LiteralPath $mfgDll -PathType Leaf) {
        $settings.VICTORY_MFG_UNLOCKER_DLL = $mfgDll
    }
}
# AMD breakable-glass alpha prepass fix (Darner `8796899`, GPL-3.0-or-later):
# leave out pixel shader cad3ecfdcdcf2a7d on AMD cards unless VICTORY_AMD_GLASS_PREPASS=1 keeps it.
if ($amdCard -and $env:VICTORY_AMD_GLASS_PREPASS -ne '1' -and $settings.VICTORY_AMD_GLASS_PREPASS -ne '1') {
    $curLeave = "$($settings.VICTORY_LEAVE_OUT)".Trim()
    $parts = @($curLeave -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    if (-not ($parts | Where-Object { $_.Equals('cad3ecfdcdcf2a7d', [StringComparison]::OrdinalIgnoreCase) })) {
        $settings.VICTORY_LEAVE_OUT = if ($parts.Count) { ($parts + 'cad3ecfdcdcf2a7d') -join ',' } else { 'cad3ecfdcdcf2a7d' }
    }
}
if ($smallRamWindows) {
    $grid = if ($settings.VICTORY_WINDOW_KB) { $settings.VICTORY_WINDOW_KB } else { 'default' }
    $tails = if ($settings.VICTORY_WINDOW_TAILS) { $settings.VICTORY_WINDOW_TAILS } else { 'default' }
    $unpooled = if ($settings.VICTORY_WINDOWS_UNPOOLED) { $settings.VICTORY_WINDOWS_UNPOOLED } else { 'default' }
    $looseRead = if ($settings.VICTORY_LOOSE_READ) { $settings.VICTORY_LOOSE_READ } else { 'default' }
    $streamBound = if ($settings.VICTORY_STREAM_BOUND) { $settings.VICTORY_STREAM_BOUND } else { 'default' }
    $reach = if ($settings.VICTORY_WINDOW_REACH_KB) { $settings.VICTORY_WINDOW_REACH_KB } else { 'default' }
    $checkLines += "Small-RAM windows selected for $([math]::Round($ramGiB, 2)) GiB RAM. Grid (KiB)=$grid, tails=$tails, unpooled=$unpooled, loose_read=$looseRead, stream_bound=$streamBound, extra mesh reach (KiB)=$reach. -NoSmallRamWindows skips this profile."
}
foreach ($line in $checkLines) { Write-Host $line }
if ($noDlss -and -not $pcFsr) {
    foreach ($key in 'VICTORY_DLSS', 'VICTORY_FRAMEGEN', 'VICTORY_FSR_FRAMEGEN', 'VICTORY_NATIVE_1440P', 'VICTORY_RENDER_1080P') {
        $settings.Remove($key)
    }
}
if ($pcFsr) {
    foreach ($key in 'VICTORY_DLSS', 'VICTORY_FRAMEGEN') {
        $settings.Remove($key)
    }
    if (-not ($More -and $More.ContainsKey('VICTORY_VFG_X'))) {
        $settings.Remove('VICTORY_VFG_X')
    }
}
if ($effectiveFgType -eq 'vfg' -and $settings.VICTORY_DLSS -ne '1') {
    if (-not $SeriesS) { Write-Host "NVIDIA VFG with the game's own upscaler uses the Series S profile." }
    $SeriesS = $true
    $settings.Remove('VICTORY_NATIVE_1440P')
    $settings.Remove('VICTORY_RENDER_1080P')
}
$console = if ($SeriesS) { 'series-s' } else { 'series-x' }
# For the menu: what it shows as the current choices, where it saves, and how it starts the game again
# (VICTORY_MENU_ARGS below, once the game's path is whole).
$settings.VICTORY_MENU_CONSOLE = $console
$settings.VICTORY_MENU_RES = $Res
$settings.VICTORY_MENU_DLSS = if ($settings.VICTORY_DLSS -eq '1') { $Dlss } elseif ($settings.VICTORY_PC_FSR -eq '1') { if ($Dlss -eq 'off') { 'quality' } else { $Dlss } } else { 'off' }
$settings.VICTORY_MENU_FRAMEGEN = if ($settings.VICTORY_FRAMEGEN -eq '1' -or $settings.VICTORY_FSR_FRAMEGEN -in '1', '4') { [string]$settings.VICTORY_FRAMEGEN_X } else { '0' }
if ($effectiveFgType -eq 'vfg') { $settings.VICTORY_MENU_FRAMEGEN = $settings.VICTORY_VFG_X }
$settings.VICTORY_MENU_FG_TYPE = if ($pcFsr) { 'fsr4' } else { $FgType }
$settings.VICTORY_MENU_FPS = [string]$fpsWanted
$settings.VICTORY_MENU_FILE = $menuFile
$settings.VICTORY_MENU_PLAY = $MyInvocation.MyCommand.Path

# Before anything starts the exe (the preload too): a processor without AVX2 is told why, instead of a crash.
& (Join-Path $PSScriptRoot 'cpu-check.ps1'); if ($LASTEXITCODE -eq 3) { exit 3 }
$victory = Join-Path $repo "target\$Build\victory.exe"
if (-not (Test-Path $victory)) {
    # Not built yet: built here, once.
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { Write-Host "No $victory, and no cargo to build it with: install Rust (README), then start this again."; exit 1 }
    Write-Host 'Building the layer (a few minutes the first time) ...'
    Push-Location $repo
    try {
        if ($Build -eq 'diag') { cargo build --locked --profile diag -p victory --features diagnostics }
        else { cargo build --release --locked -p victory }
    } finally { Pop-Location }
    if (-not (Test-Path $victory)) { Write-Host "The build did not make $victory."; exit 1 }
}
if (-not (Test-Path -LiteralPath $Exe)) { Write-Host "No $Exe."; exit 1 }
# VICTORY_PRELOAD_AUTO=1: whether the shaders need rebuilding before this start, read from the stamps beside the
# library alone (no card open here), as known::auto_preload in crates\victory-gpu\src\pipeline\known.rs does it.
# 'run: <why>' (victory.exe then compares again with the card open, and ends at once when nothing changed),
# 'skip: <why>', or 'none: <why>' (nothing to rebuild: no earlier run has drawn yet).
function Get-ShaderPreloadNeed([string]$LibDir, [string]$Victory) {
    if (-not $LibDir) { return 'run: the cache folder was not found here (victory.exe checks)' }
    $known = Join-Path $LibDir 'known-pipelines.bin'
    if (-not (Test-Path -LiteralPath $known)) { return 'none: no earlier run on this PC yet (the first load makes them)' }
    $read = {
        param($file)
        $path = Join-Path $LibDir $file
        if (-not (Test-Path -LiteralPath $path)) { return $null }
        $s = @{ fingerprint = ''; exe = '' }
        foreach ($line in Get-Content -LiteralPath $path -ErrorAction SilentlyContinue) {
            if ($line -match '^(fingerprint|exe)=(.*)$') { $s[$Matches[1]] = $Matches[2].Trim() }
        }
        if ($s.fingerprint) { $s } else { $null }
    }
    $prepared = & $read 'preload-prepared.txt'
    $opened = & $read 'preload-opened.txt'
    # This program as known::exe_id() writes it: the path in lower case, its size, and its time in whole seconds.
    $fi = Get-Item -LiteralPath $Victory
    $exe = '{0} {1} {2}' -f $fi.FullName.ToLowerInvariant(), $fi.Length, ([DateTimeOffset]$fi.LastWriteTimeUtc).ToUnixTimeSeconds()
    if (-not $prepared) { return 'run: no finished shader rebuild is recorded for this cache' }
    if ($prepared.exe -ne $exe) { return 'run: a different victory.exe from the last rebuild (an update, or another fork or build was played)' }
    if ($opened -and $opened.exe -eq $exe -and $opened.fingerprint -ne $prepared.fingerprint) {
        return 'run: the last run''s shaders differed (a setting or the graphics driver changed)'
    }
    return 'skip: ready for this build, card and driver'
}
function Initialize-D3D12Runtime([int]$WindowsBuild, [string]$ExeDir) {
    if ($WindowsBuild -ge 22000) { return }
    try {
        $dir = Join-Path $ExeDir 'D3D12'
        $dll = Join-Path $dir 'D3D12Core.dll'
        if (Test-Path -LiteralPath $dll -PathType Leaf) { return }
        Write-Host "Windows 10 needs Microsoft's newer Direct3D 12 runtime. Fetching it once from Microsoft's NuGet (about 22 MB)."
        & (Join-Path $PSScriptRoot 'get-d3d12.ps1') -To $dir
        if (-not (Test-Path -LiteralPath $dll -PathType Leaf)) { throw 'D3D12Core.dll is missing.' }
    } catch {
        Write-Host "Continuing without the newer Direct3D 12 runtime: $_"
        Write-Host "To get it manually, run Get-D3D12.cmd -To ""$dir""."
    }
}
if (-not $NoD3D12) {
    Initialize-D3D12Runtime ([Environment]::OSVersion.Version.Build) (Split-Path -Parent $victory)
}
# Absolute before the folder changes below: the title is started from the repository's folder, where a
# relative path would not be found (the check above looks from the folder the launcher was started in).
$Exe = (Resolve-Path -LiteralPath $Exe).ProviderPath
# Whole, as the restart starts from the repository's folder too.
$given.Exe = $Exe
$settings.VICTORY_MENU_ARGS = Format-RestartArgs $given $More
# Switches left over in this window are cleared; path settings and the named card stay (victory.toml gives the paths otherwise).
$paths = 'VICTORY_REPORT_DETAILS', 'VICTORY_RAM16_PROFILE', 'VICTORY_SMALL_RAM_WINDOWS', 'VICTORY_CONFIG', 'VICTORY_HOME', 'VICTORY_LOG', 'VICTORY_ADAPTER', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR', 'VICTORY_STREAMLINE_DIR', 'VICTORY_FIDELITYFX_DIR', 'VICTORY_VFG_RUNTIME'
Get-ChildItem Env:VICTORY_* -ErrorAction SilentlyContinue | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
if ($menuRestart) { $env:VICTORY_MENU_RESTART = $menuRestart }

$logs = Join-Path $env:LOCALAPPDATA 'victory\logs'; New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ('victory-nvidia-{0:yyyyMMdd-HHmmss}.log' -f (Get-Date))
$writer = [IO.StreamWriter]::new($log, $false, [Text.UTF8Encoding]::new($false)); $writer.AutoFlush = $true
$writer.WriteLine("# console=$console build=$Build preload=$preload card_mb=$cardMB card8=$(if ($card8On) { 'on' } else { 'off' }) switches: " + (($settings.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' '))
if ($reportDetails) {
    if ($card8On) { $launchReasons += "8 GB profile on $card8How." }
    foreach ($reason in $launchReasons) { $writer.WriteLine("# launcher: $reason") }
}
if ($checkRead) { $writer.WriteLine("# check: $checkRead") }
foreach ($line in $checkLines) { $writer.WriteLine("# check: $line") }
Write-Host "Log: $log"
Push-Location $repo   # victory.toml is read from here
try {
    if ($PreloadOnly) {
        # Preload shaders using this start's full settings and exit cleanly without starting the game.
        Write-Host 'Preloading shaders for your current settings. This takes a while (see the lines below).'
        $began = Get-Date
        & $victory preload ([IO.Path]::GetDirectoryName($Exe)) 2>&1 | ForEach-Object { $line = "$_"; $writer.WriteLine("# preload: $line"); $line }
        $preloadCode = $LASTEXITCODE
        $how = if ($preloadCode -eq 0) { 'done' } else { "ended with code $preloadCode" }
        $said = 'Preload {0} after {1:N1} min.' -f $how, ((Get-Date) - $began).TotalMinutes
        $writer.WriteLine("# $said"); Write-Host $said
        $writer.Dispose()
        exit $preloadCode
    }
    elseif ($preload) {
        # With this start's switches (the translations depend on them); its lines go to the log too.
        Write-Host 'Preloading shaders before the game starts. This takes a while (see the lines below).'
        $began = Get-Date
        # (Split-Path -LiteralPath with -Parent: no such parameter set in Windows PowerShell 5.1.)
        & $victory preload ([IO.Path]::GetDirectoryName($Exe)) 2>&1 | ForEach-Object { $line = "$_"; $writer.WriteLine("# preload: $line"); $line }
        $how = if ($LASTEXITCODE -eq 0) { 'done' } else { "ended with code $LASTEXITCODE" }
        $said = 'Preload {0} after {1:N1} min. Starting the game.' -f $how, ((Get-Date) - $began).TotalMinutes
        $writer.WriteLine("# $said"); Write-Host $said
        if ($preloadThen) { Write-Host $preloadThen }
    }
    elseif ($settings.VICTORY_PRELOAD_AUTO -eq '1') {
        $need = Get-ShaderPreloadNeed $libDir $victory
        $writer.WriteLine("# shaders: $need")
        if ($need -like 'run:*') {
            Write-Host "Shaders need rebuilding before the game starts ($($need.Substring(4).Trim()))."
            Write-Host 'Rebuilding the shaders your earlier runs used (about 5-10 minutes after an update or after playing another build; closing this window just runs it again next start).'
            $began = Get-Date
            & $victory preload ([IO.Path]::GetDirectoryName($Exe)) --used --auto 2>&1 | ForEach-Object { $line = "$_"; $writer.WriteLine("# preload: $line"); $line }
            $how = if ($LASTEXITCODE -eq 0) { 'done' } else { "ended with code $LASTEXITCODE" }
            $said = 'Shader check {0} after {1:N1} min. Starting the game.' -f $how, ((Get-Date) - $began).TotalMinutes
            $writer.WriteLine("# $said"); Write-Host $said
        }
        elseif ($need -like 'skip:*') { Write-Host "Shaders: $($need.Substring(5).Trim())." }
    }
}
finally { Pop-Location }
Push-Location $repo
try {
    & $victory run $Exe --console $console --execute 2>&1 | ForEach-Object { $line = "$_"; $writer.WriteLine($line); $line }
    $code = $LASTEXITCODE
    if ($reportDetails) { $writer.WriteLine("# victory exit code: $code") }
}
finally { Pop-Location; $writer.Dispose() }
# Only a line (scripts\report.ps1 reads the log when asked).
Write-Host 'A short report of this run (no names or paths, for whoever helps you): double-click REPORT.cmd (or PLAY_FRAMEGEN.cmd report)'
# What `victory run` returned: a title that failed is a failed start for whoever called this script.
exit $code
