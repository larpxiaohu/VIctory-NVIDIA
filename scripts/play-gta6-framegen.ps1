# One-click GTA VI on Xiaohu (foxhound base): DLSS Super Resolution + DLSS frame generation.
# PLAY_FRAMEGEN.cmd runs this. What it does, in order:
#   1. finds the game folder (game_dir.txt in this folder, else near this folder, else a search of every drive; asks if none)
#   2. backs up the saves (%LOCALAPPDATA%\victory\data\7952987A) and checks every file by SHA-256
#   3. gets NVIDIA's DLSS files once (scripts\get-nvidia-sdks.ps1, from github.com/NVIDIA-RTX/Streamline)
#   4. starts scripts\play-foxhound.ps1, which builds the layer the first time (a few minutes)
# Modes: 1 Series X 1440p + DLSS Quality + frame generation 2x
#        2 same without frame generation
#        3 Series S + DLSS/FSR Quality + frame generation 2x (Recommended, default)
#        4 Series X 1440p + DLSS Performance + frame generation 2x
#        7 LOW SPEC (8 GB cards): Series S + DLSS Performance + frame generation 2x + the 8 GB profile
#          (less texture memory, a little softer; it turns itself on anyway on a card under 10 GB)
param(
    [ValidateSet('1', '2', '3', '4', '5', '6', '7')][string]$Mode = '3',
    [string]$GameDir = '',
    [switch]$Check,
    [switch]$PreloadOnly,
    [switch]$NoBackup,
    # Enable facial mesh relocation compute to fix missing character face meshes.
    [switch]$FaceMeshFix,
    # 16 GB RAM profile: Series S, no frame generation, lower texture/worker/staging memory caps.
    [switch]$Ram16
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent

# Title pipeline hashes: face mesh relocation and heat haze / refraction.
# Both are skipped by default for performance; -FaceMeshFix keeps only heat haze skipped.
$FACE_MESH_RELOCATION_HASH = '02384a60fda6f2d0'
$HEAT_HAZE_HASH = '731a39171b568298'

# A game folder holds the executable and its data (a lone copy of the exe does not count). Paths are taken as they
# are written (a folder may be called "[Repack]"); one that cannot be a path at all is simply not a game folder.
function Test-GameDir([string]$d) {
    try {
        if (-not $d -or -not (Test-Path -LiteralPath (Join-Path $d 'game_scarlett_master.exe'))) { return $false }
        return (Test-Path -LiteralPath (Join-Path $d 'shaders.rpf')) -or (Test-Path -LiteralPath (Join-Path $d 'MicrosoftGame.config'))
    } catch { return $false }
}
function Find-GameDir {
    $txt = Join-Path $repo 'game_dir.txt'
    if (Test-Path -LiteralPath $txt) {
        $first = Get-Content -LiteralPath $txt -Encoding UTF8 -TotalCount 1
        $d = if ($first) { "$first".Trim().Trim('"') } else { '' }
        if (Test-GameDir $d) { return $d }
    }
    # Near this folder first: it is usually put beside the game folder, or inside it. Three levels up, and the
    # folders next to each of them.
    $up = Split-Path $repo -Parent
    for ($i = 0; $i -lt 3 -and $up; $i++) {
        if (Test-GameDir $up) { return $up }
        foreach ($c in @(Get-ChildItem -LiteralPath $up -Directory -ErrorAction SilentlyContinue)) { if (Test-GameDir $c.FullName) { return $c.FullName } }
        $up = Split-Path $up -Parent
    }
    foreach ($drive in (Get-PSDrive -PSProvider FileSystem | Where-Object { $null -ne $_.Free })) {
        $cands = @(Get-ChildItem -LiteralPath $drive.Root -Directory -ErrorAction SilentlyContinue)
        $cands += @($cands | ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Directory -ErrorAction SilentlyContinue })
        foreach ($c in $cands) { if (Test-GameDir $c.FullName) { return $c.FullName } }
    }
    return $null
}

if (-not $GameDir) { $GameDir = Find-GameDir }
if (-not (Test-GameDir $GameDir)) {
    Write-Host 'Game folder not found. It is the folder that holds game_scarlett_master.exe with its data beside it.'
    # Asked for here and kept in game_dir.txt, so it is asked once (not when only checking).
    while (-not $Check -and [Environment]::UserInteractive) {
        $typed = Read-Host 'Paste its full path and press Enter (just Enter: give up)'
        if (-not $typed) { break }
        $typed = $typed.Trim().Trim('"')
        if (Test-GameDir $typed) {
            $typed = (Resolve-Path -LiteralPath $typed).Path
            try {
                [System.IO.File]::WriteAllText((Join-Path $repo 'game_dir.txt'), $typed, (New-Object System.Text.UTF8Encoding($false)))
                Write-Host "Saved in game_dir.txt: $typed"
            } catch { Write-Host "Could not write game_dir.txt here (it will be asked again next time): $typed" }
            $GameDir = $typed
            break
        }
        Write-Host "No game_scarlett_master.exe with its data in: $typed"
    }
    if (-not (Test-GameDir $GameDir)) {
        Write-Host 'Put its full path on the first line of game_dir.txt in this folder (game_dir.example.txt shows how).'
        exit 1
    }
}
$gameExe = Join-Path $GameDir 'game_scarlett_master.exe'

if ($Ram16) {
    $opts = @{ SeriesS = $true; Ram16 = $true }
    $what = '16 GB RAM profile: Series S, DLSS Quality, no frame generation, lower texture/worker/staging memory'
} else {
    switch ($Mode) {
        '1' { $opts = @{ FrameGen = $true }; $what = 'Series X 2560x1440, DLSS Quality, frame generation 2x' }
        '2' { $opts = @{}; $what = 'Series X 2560x1440, DLSS Quality, no frame generation' }
        '3' { $opts = @{ SeriesS = $true; FrameGen = $true }; $what = 'Series S, DLSS/FSR Quality, frame generation 2x (Recommended, default)' }
        '4' { $opts = @{ Dlss = 'performance'; FrameGen = $true }; $what = 'Series X 2560x1440, DLSS Performance, frame generation 2x' }
        '5' { $opts = @{ SeriesS = $true; Dlss = 'performance'; FrameGen = $true; Fps = 1000 }; $what = 'EXTREME: Series S, DLSS Performance, frame generation 2x, no cap, big pools, High priority' }
        '6' { $opts = @{ Dlss = 'performance'; FrameGen = $true; Fps = 1000 }; $what = 'EXTREME: Series X 2560x1440, DLSS Performance, frame generation 2x, no cap, big pools, High priority' }
        '7' { $opts = @{ SeriesS = $true; Dlss = 'performance'; FrameGen = $true; Card8GB = $true }; $what = 'LOW SPEC: Series S, DLSS Performance, frame generation 2x, the 8 GB profile (less texture memory)' }
    }
}
$slDefault = Join-Path $repo 'nvidia-sdk\Streamline\bin\x64'
$sl = if ($env:VICTORY_STREAMLINE_DIR) { $env:VICTORY_STREAMLINE_DIR } else { $slDefault }
$slCustom = [bool]$env:VICTORY_STREAMLINE_DIR
$victory = Join-Path $repo 'target\release\victory.exe'
# The checks play-foxhound.ps1 makes before the game loads (scripts\launch-checks.ps1; GPU scheduling read there).
$checks = $false
try { . (Join-Path $PSScriptRoot 'launch-checks.ps1'); $checks = [bool](Get-Command Format-LaunchChecks -ErrorAction SilentlyContinue) } catch { }
$adapter = $env:VICTORY_ADAPTER
$savedFgType = ''
$menuFile = Join-Path $repo 'victory-settings.txt'
if (Test-Path -LiteralPath $menuFile) {
    foreach ($line in Get-Content -LiteralPath $menuFile -ErrorAction SilentlyContinue) {
        if ($line -match '^\s*VICTORY_ADAPTER\s*=(.+)$') { $adapter = $Matches[1].Trim() }
        elseif ($line -match '^\s*VICTORY_MENU_FG_TYPE\s*=(.+)$') { $savedFgType = $Matches[1].Trim() }
        elseif ($line -match '^\s*VICTORY_STREAMLINE_DIR\s*=(.*)$') {
            $v = $Matches[1].Trim()
            if ($v) { $sl = $v; $slCustom = $true }
            else { $sl = if ($env:VICTORY_STREAMLINE_DIR) { $env:VICTORY_STREAMLINE_DIR } else { $slDefault }; $slCustom = [bool]$env:VICTORY_STREAMLINE_DIR }
        }
    }
}
$selectedCard = if ($checks -and (Get-Command Get-SelectedCard -ErrorAction SilentlyContinue)) { Get-SelectedCard $adapter } else { $null }
$gpuName = if ($selectedCard) { [string]$selectedCard.Name } elseif ($checks) { Get-CardOwnMB $adapter -NameOnly } else { '' }
if (-not $gpuName) {
    $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)
    $gpuName = ($gpus | Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -First 1).Name
    if (-not $gpuName) {
        $gpuName = ($gpus | Where-Object { $_.Name -match 'Radeon|\bAMD\b' } | Select-Object -First 1).Name
    }
}
$noDlss = $checks -and (Test-CardWithoutDlss $gpuName)
$amdFsr4 = $checks -and (Test-AmdFsr4Card $gpuName)
if ($noDlss -and -not $amdFsr4) { $what = 'Series S, game upscaling, no frame generation' }
elseif ($amdFsr4) { $what = $what -replace 'DLSS', 'AMD FSR 3.1/4' }
$hags = if ($checks) { Get-HagsState } else { '' }
$hagsText = switch ($hags) {
    'on' { 'on' }
    'default' { 'default (on in Windows 11)' }
    'off' { 'off: frame generation needs it (Settings > System > Display > Graphics)' }
    default { 'not read' }
}

if ($Check) {
    Write-Host "repo:    $repo"
    Write-Host "game:    $gameExe"
    Write-Host "mode:    $(if ($Ram16) { '16gb' } else { $Mode }) ($what)"
    Write-Host "DLSS:    $(if ($noDlss) { 'unavailable on this card' } elseif (Test-Path (Join-Path $sl 'sl.interposer.dll')) { 'present' } else { 'not yet (downloaded at first start)' })"
    if ($amdFsr4) {
        $fsrState = if (Test-PcFsrFiles (Get-FsrDir $repo -IncludeUpscaler)) { 'present' } else { 'downloaded on first start (~85 MB)' }
        Write-Host "AMD FSR: PC FidelityFX FSR 3.1 / FSR 4 upscaler and frame generation files $fsrState."
    } elseif ($noDlss) {
        $fsrState = if (Test-FsrFiles (Get-FsrDir $repo)) { 'present' } else { 'downloaded on first start' }
        Write-Host "FSR 3:   files $fsrState. Frame generation needs DLSS and stays off on this card."
    }
    Write-Host "built:   $(if (Test-Path $victory) { 'yes' } else { 'no (built at first start)' })"
    Write-Host "HAGS:    $hagsText"
    # The same lines the start shows (the 8 GB profile as the launcher sets it by itself).
    if ($checks) {
        $ErrorActionPreference = 'Continue'
        try {
            $cardMB = if ($selectedCard) { [int64]$selectedCard.DedicatedMB } else { Get-CardOwnMB $adapter }
            $r = Get-LaunchReadings $GameDir (Get-CacheDir $env:VICTORY_CACHE_DIR $repo)
            $small = $cardMB -gt 0 -and $cardMB -lt $card8BelowMB
            $found = @(Format-LaunchChecks $r ([bool]$opts.FrameGen -and -not $noDlss) $cardMB $small '(the launcher turns it on; -NoCard8GB there turns it off)')
            $pages = (@($r.PageDrives) | ForEach-Object { "$($_.TrimEnd('\')) $([int]($r.FreeMB[$_] / 1024)) GB free" }) -join ', '
            Write-Host ("memory:  RAM {0:N1} GB, with the page files up to about {1:N0} GB; page files on {2}; %LOCALAPPDATA% on {3}, {4} GB free" -f ($r.RamMB / 1024), ($r.CommitMB / 1024), $(if ($pages) { $pages } else { 'none' }), "$($r.DataDrive)".TrimEnd('\'), [int]($r.FreeMB[$r.DataDrive] / 1024))
            if ($r.GameDrive) { Write-Host ("disks:   the game's folder on {0}, {1} GB free (whether that drive spins is not checked)" -f "$($r.GameDrive)".TrimEnd('\'), [int]($r.FreeMB[$r.GameDrive] / 1024)) }
            Write-Host "card:    $(if ($cardMB -gt 0) { "$cardMB MB of its own memory" } else { 'own memory not read' })"
            if (Get-Command Get-ShaderCacheStatus -ErrorAction SilentlyContinue) {
                $ss = Get-ShaderCacheStatus -Repo $repo -SettingsFile $menuFile
                Write-Host "shaders: $($ss.Summary)"
                if ($ss.CheckLine) { $found += $ss.CheckLine }
            }
            if ($found.Count) { $found | ForEach-Object { Write-Host "CHECK:   $_" } } else { Write-Host 'checks:  nothing wrong' }
        }
        catch { Write-Host 'checks:  could not be made' }
    }
    exit 0
}
if (Get-Process victory -ErrorAction SilentlyContinue) { Write-Host 'The game is already running. Close it first.'; exit 1 }

if ($PreloadOnly) {
    $env:VICTORY_GAME_DIR = $GameDir
    $ErrorActionPreference = 'Continue'
    & (Join-Path $PSScriptRoot 'play-foxhound.ps1') -Exe $gameExe -Build release -Dlss off -PreloadOnly
    exit $LASTEXITCODE
}

# 2. Saves backup, verified file by file.
if (-not $NoBackup) {
    $src = Join-Path $env:LOCALAPPDATA 'victory\data\7952987A'
    if (Test-Path $src) {
        $root = if (Test-Path 'D:\') { 'D:\victory-save-backups' } else { Join-Path $env:USERPROFILE 'victory-save-backups' }
        $dst = Join-Path $root ('7952987A-{0:yyyyMMdd-HHmmss}-before-nvidia' -f (Get-Date))
        New-Item -ItemType Directory -Force $root | Out-Null
        Copy-Item $src $dst -Recurse -Force
        $files = @(Get-ChildItem $src -Recurse -File)
        $bad = 0
        foreach ($f in $files) {
            $t = Join-Path $dst $f.FullName.Substring($src.Length)
            try {
                if (-not (Test-Path $t) -or (Get-FileHash $f.FullName).Hash -ne (Get-FileHash $t).Hash) { $bad++ }
            } catch { $bad++ }
        }
        if ($bad) { Write-Host "Save backup check failed ($bad of $($files.Count) files). Not starting."; exit 1 }
        Write-Host "Saves backed up and checked: $dst ($($files.Count) files)"
    }
}

# 3. NVIDIA's DLSS and frame generation files, once (skip auto-download when a custom VICTORY_STREAMLINE_DIR is configured).
if (-not $noDlss -and -not $slCustom -and -not (Test-Path (Join-Path $sl 'sl.interposer.dll'))) {
    Write-Host 'Getting NVIDIA DLSS files (about 70 MB, once) ...'
    try { & (Join-Path $PSScriptRoot 'get-nvidia-sdks.ps1') }
    catch { Write-Host "Could not get them ($($_.Exception.Message)): the game runs without DLSS and frame generation." }
}
# (GPU scheduling off with frame generation: play-foxhound.ps1's checks say it, with the others, before the game loads.)

# 4. Start (play-foxhound.ps1 builds target\release\victory.exe the first time).
if (-not (Test-Path $victory)) { Write-Host 'First start: building the layer, a few minutes ...' }
Write-Host "Starting GTA VI on Xiaohu: $what"
Write-Host 'In the game: F1 settings menu, F3 stats panel. Keep this window open while playing.'
$env:VICTORY_GAME_DIR = $GameDir
$ErrorActionPreference = 'Continue'
# foxhound reads these but play-foxhound.ps1 does not set them: AnyXboxX's worker pools for 16/24+ logical CPUs
# (measured on an RTX 4070 SUPER: heavy scenes +22-29 %) and Vice-Tay's placed order. GTA6_NO_TUNE=1: leave them out.
$cpus = [Environment]::ProcessorCount
$more = @{ VICTORY_PLACED_ORDER = '1' }
if ($cpus -ge 24) { $more.VICTORY_THIN_THREADS = '12'; $more.VICTORY_UNDER_THREADS = '8'; $more.VICTORY_LAND_THREADS = '8' }
elseif ($cpus -ge 16) { $more.VICTORY_THIN_THREADS = '12'; $more.VICTORY_UNDER_THREADS = '8'; $more.VICTORY_LAND_THREADS = '6' }
# Extreme: the landing pool sat full at 8 (x6.1-6.6 of 8 in AnyXboxX's heavy scenes), one more pipeline worker.
if (-not $Ram16 -and ($Mode -in @('5', '6')) -and $cpus -ge 24) { $more.VICTORY_LAND_THREADS = '12'; $more.VICTORY_PIPELINE_WORKERS = '4' }
if ($env:GTA6_NO_TUNE -eq '1') { $more = @{}; Write-Host 'GTA6_NO_TUNE=1: foxhound defaults (no pool or placed-order tuning).' }
else { Write-Host ("Tuning for {0} logical CPUs: {1}" -f $cpus, (($more.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' ')) }
if ($FaceMeshFix) {
    $more.VICTORY_LEAVE_OUT = $HEAT_HAZE_HASH
    Write-Host "Face mesh relocation enabled (kept $FACE_MESH_RELOCATION_HASH; heat haze remains skipped)."
}
$opts.More = $more
# RTX 50 cards do multi frame generation: 4x there (the layer asks the driver and gives no more than it does).
# GTA6_FRAMEGEN_X=2..6 overrides. RTX 40 stays at 2x. NVIDIA VFG defaults to 2x unless explicitly picked.
$menuFgType = ''
if (Test-Path -LiteralPath $menuFile) {
    foreach ($line in Get-Content -LiteralPath $menuFile -ErrorAction SilentlyContinue) {
        if ($line -match '^\s*VICTORY_MENU_FG_TYPE\s*=(.+)$') { $menuFgType = $Matches[1].Trim() }
    }
}
if ($opts.FrameGen -and $amdFsr4) {
    $opts.FrameGenX = 2
    Write-Host ('GPU: {0}; AMD FSR 4 / FSR 3 frame generation 2x (FSR: 2X MAX)' -f $gpuName)
} elseif ($opts.FrameGen -and -not $noDlss) {
    if ($menuFgType -in 'fsr', 'fsr4') {
        $opts.FrameGenX = 2
        Write-Host ('GPU: {0}; frame generation 2x (FSR: 2X MAX)' -f $gpuName)
    } else {
        if ($env:GTA6_FRAMEGEN_X -match '^[2-6]$') { $opts.FrameGenX = [int]$env:GTA6_FRAMEGEN_X }
        elseif ($gpuName -match 'RTX\s*50\d\d' -and $menuFgType -ne 'vfg') { $opts.FrameGenX = 4 }
        $fgx = if ($opts.FrameGenX) { $opts.FrameGenX } else { 2 }
        Write-Host ('GPU: {0}; frame generation {1}x' -f $gpuName, $fgx)
    }
}
if (-not $Ram16 -and $Mode -in @('5', '6')) {
    # Raise the game to High priority once it is up (the submitting thread is the limit).
    $null = Start-Job -ArgumentList $repo -ScriptBlock {
        param($r)
        $end = (Get-Date).AddMinutes(15)
        while ((Get-Date) -lt $end) {
            $p = Get-Process victory -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$r*" }
            if ($p) { $p | ForEach-Object { $_.PriorityClass = 'High' }; break }
            Start-Sleep -Seconds 2
        }
    }
    Write-Host 'Extreme: the game process goes to High priority once it starts.'
}
& (Join-Path $PSScriptRoot 'play-foxhound.ps1') -Exe $gameExe -Build release @opts
