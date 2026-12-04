# Checks made before the game loads, for play-foxhound.ps1 and PLAY_FRAMEGEN.cmd check (dot-sourced by both): one
# line for each thing that is wrong, nothing when all is well; they never stop the start. The readings are quick
# (the registry and .NET, no WMI query; the card's memory below asks WMI once for the cards present) and never
# throw: a reading that fails is 0 or empty, and its check is left out.

# Below this much of the card's own memory (MB) the 8 GB profile is on (play-foxhound.ps1's $card8). The same limit
# is CARD8_BELOW_MB in apps\victory\src\play.rs (a test there reads this file).
$card8BelowMB = 10000
# Windows sees a little less RAM than is installed (32 GB installed shows as 30-32 GB): under 30 GB seen is under 32
# GB installed.
$checkRamMB = 30720
# RAM and page file together (the commit limit), warned under this: measured on a 32 GB PC, the game alone commits
# about 27-28 GB at a load (30 at most) and the whole system 47.5 GB (median) to 54.2 GB.
$checkCommitGB = 60
$checkCommitMB = $checkCommitGB * 1024
# Free space wanted on the page file's drive (it may need to grow) and on %LOCALAPPDATA%'s drive (shader and
# pipeline caches, saves, logs).
$checkFreeMB = 10240
# Shown when this PC has no pipeline library yet (the first start, or the cache folder emptied); kept here only. The
# times are from the new-user runs on a 32 GB PC with an RTX 4070.
$coldStartLine = 'First start on this PC: the first load takes longer (here it took about 2 minutes to the world, with one pause of up to a minute while shaders and pipelines are made). Later starts are faster; brief pauses can still come the first time you see new places.'

function Test-SmallRamWindows([double]$RamGiB) {
    $RamGiB -gt 0 -and $RamGiB -le 16.5
}

# The folder the game keeps its caches in, as crates\victory-core\src\config.rs finds it: $Named (VICTORY_CACHE_DIR as
# this start sets it), else cache_dir in the config file (VICTORY_CONFIG, else victory.toml in $Repo), else
# VICTORY_HOME\cache, else %LOCALAPPDATA%\victory\cache. A relative path is taken from $Repo, the folder the game is
# started in. '' where none can be made out.
function Get-CacheDir([string]$Named, [string]$Repo) {
    $full = { param($p) if ([IO.Path]::IsPathRooted($p) -or -not $Repo) { $p } else { [IO.Path]::GetFullPath((Join-Path $Repo $p)) } }
    try {
        if ("$Named".Trim()) { return & $full "$Named".Trim() }
        $toml = if ($env:VICTORY_CONFIG) { & $full $env:VICTORY_CONFIG } elseif ($Repo) { Join-Path $Repo 'victory.toml' } else { '' }
        if ($toml -and (Test-Path -LiteralPath $toml)) {
            foreach ($line in [IO.File]::ReadAllLines($toml)) {
                if ($line -match "^\s*cache_dir\s*=\s*['""]([^'""]+)['""]") { return & $full $Matches[1] }
            }
        }
        if ($env:VICTORY_HOME) { return Join-Path (& $full $env:VICTORY_HOME) 'cache' }
        if ($env:LOCALAPPDATA) { return Join-Path $env:LOCALAPPDATA 'victory\cache' }
    }
    catch { }
    return ''
}

# nvidia-smi's memory.total in MB, only where it answers with one card within 3 s (a stuck driver must not hold the
# start); else 0.
function Get-SmiMB {
    try {
        $smi = Get-Command nvidia-smi -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $smi) { return [int64]0 }
        $info = [Diagnostics.ProcessStartInfo]::new($smi.Source, '--query-gpu=memory.total --format=csv,noheader,nounits')
        $info.UseShellExecute = $false; $info.RedirectStandardOutput = $true; $info.RedirectStandardError = $true; $info.CreateNoWindow = $true
        $p = [Diagnostics.Process]::Start($info)
        $out = $p.StandardOutput.ReadToEndAsync()
        if (-not $p.WaitForExit(3000)) { try { $p.Kill() } catch { }; return [int64]0 }
        $lines = @($out.Result -split '\r?\n' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        if ($lines.Count -eq 1 -and $lines[0] -match '^\d+$') { return [int64]$lines[0] }
    }
    catch { }
    return [int64]0
}
# The card's own memory in MB, or 0 where it cannot be read (then no profile; the start goes on). From the display
# adapters' registry keys, for the card the game takes: the one $Named (VICTORY_ADAPTER) names, else of the cards
# with 2 GB or more the first with a monitor on it, else the one with the most. HardwareInformation.qwMemorySize is
# taken as it is; the older .MemorySize (a DWORD, as Win32_VideoController's AdapterRAM) stops at 4 GB, so a reading
# of 0 or of 4095 MB or more from it is "not known" (-1). A card not known: nvidia-smi, only with one NVIDIA card
# (one line) and the card named NVIDIA; else 0.
function Get-CardOwnMB([string]$Named, [switch]$NameOnly) {
    try {
        $own = @{}
        $class = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
        foreach ($key in Get-ChildItem $class -ErrorAction SilentlyContinue) {
            if ($key.PSChildName -notmatch '^\d{4}$') { continue }
            $p = Get-ItemProperty $key.PSPath -ErrorAction SilentlyContinue
            if (-not $p -or -not $p.DriverDesc) { continue }
            $v = $p.'HardwareInformation.qwMemorySize'
            $capped = $null -eq $v
            if ($capped) { $v = $p.'HardwareInformation.MemorySize' }
            if ($null -eq $v) { continue }   # no memory written at all (a virtual display): not a card
            $bytes = [uint64]0
            if ($v -is [byte[]]) {
                if ($v.Length -ge 8) { $bytes = [BitConverter]::ToUInt64($v, 0) } elseif ($v.Length -ge 4) { $bytes = [BitConverter]::ToUInt32($v, 0) }
            }
            elseif ($v -is [int]) { $bytes = [BitConverter]::ToUInt32([BitConverter]::GetBytes($v), 0) }
            else { $bytes = [uint64]$v }
            $mb = [int64][math]::Floor($bytes / 1MB)
            if ($mb -le 0 -or ($capped -and $mb -ge 4095)) { $mb = [int64]-1 }
            # A name met twice (two of the same card, or an old key left behind): its larger memory.
            if (-not $own.ContainsKey($p.DriverDesc) -or $mb -gt $own[$p.DriverDesc]) { $own[$p.DriverDesc] = $mb }
        }
        # Only cards present now (old drivers' keys stay in the registry).
        $present = @(Get-CimInstance Win32_VideoController -OperationTimeoutSec 3 -ErrorAction SilentlyContinue | Where-Object { $own.ContainsKey($_.Name) })
        $Named = "$Named".Trim()
        $card = $null
        if ($Named) { $card = $present | Where-Object { $_.Name -like "*$Named*" } | Select-Object -First 1 }
        # (A card not known may be the large one: taken here too, then asked of nvidia-smi.)
        if (-not $card) { $card = $present | Where-Object { ($own[$_.Name] -ge 2048 -or $own[$_.Name] -eq -1) -and $_.CurrentHorizontalResolution } | Select-Object -First 1 }
        if (-not $card) { $card = $present | Sort-Object { $own[$_.Name] } -Descending | Select-Object -First 1 }
        if ($NameOnly) {
            if ($card) { return [string]$card.Name }
            # A missing memory registry key need not hide the only card on the PC.
            $names = @(Get-CimInstance Win32_VideoController -OperationTimeoutSec 3 -ErrorAction SilentlyContinue |
                Select-Object -ExpandProperty Name)
            if ($Named) {
                $match = $names | Where-Object { $_ -like "*$Named*" } | Select-Object -First 1
                if ($match) { return $match }
            }
            if ($names.Count -eq 1) { return $names[0] }
            return ''
        }
        if ($card -and $own[$card.Name] -gt 0) { return [int64]$own[$card.Name] }
        if ($card -and $card.Name -like 'NVIDIA*') { return Get-SmiMB }
        if (-not $card) { return Get-SmiMB }
    }
    catch { }
    if ($NameOnly) { return '' }
    return [int64]0
}

# Unknown adapters keep the existing launcher defaults.
function Test-CardWithoutDlss([string]$Name) {
    return $Name -match 'Radeon|\bAMD\b|Intel|GeForce GTX|GeForce GT\s'
}

function Test-NeedsFsrFiles([string]$Name, [string]$FgType) {
    if ($FgType -eq 'fsr' -or (Test-CardWithoutDlss $Name)) { return $true }
    if ($FgType -eq 'dlss' -or $FgType -eq 'vfg' -or $Name -notmatch 'NVIDIA|GeForce|Quadro') { return $false }
    # Match streamline::dlss_framegen_card, including workstation cards.
    return $Name -match 'Quadro' -or $Name -notmatch ' Ada|Blackwell|RTX PRO|RTX\s*(40|50)\d\d(?!\d)'
}

# RTX 20/30 (and Turing/Ampere RTX workstation) cards: cannot run DLSS Frame Generation;
# NVIDIA VFG is the recommended `auto` choice when its official runtime files are present.
function Test-VfgAutoCard([string]$Name) {
    if (-not $Name) { return $false }
    if (Test-CardWithoutDlss $Name) { return $false }
    if ($Name -match 'Quadro\s+RTX') { return $true }
    if ($Name -match ' Ada|Blackwell|RTX PRO|RTX\s*(40|50)\d\d(?!\d)') { return $false }
    return ($Name -match 'RTX\s*(20|30)\d\d(?!\d)') -or ($Name -match 'TITAN\s+RTX|RTX\s+A\d')
}

function Test-VfgFiles([string]$Dir) {
    if (-not $Dir) { return $false }
    foreach ($file in 'cudart64_12.dll', 'NVCVImage.dll', 'nvngxruntime.dll', 'NVVideoEffects.dll', 'nvVFXVideoFrameGeneration.dll') {
        if (-not (Test-Path -LiteralPath (Join-Path $Dir $file) -PathType Leaf)) { return $false }
    }
    return $true
}

function Get-VfgDir([string]$Repo) {
    if ($env:VICTORY_VFG_RUNTIME) { return $env:VICTORY_VFG_RUNTIME }
    $local = Join-Path $Repo 'nvidia-sdk\vfg'
    if (Test-VfgFiles $local) { return $local }
    $appHome = if ($env:VICTORY_HOME) { $env:VICTORY_HOME } else { Join-Path $env:LOCALAPPDATA 'victory' }
    $installed = Join-Path $appHome 'nvidia-sdk\vfg'
    if (Test-VfgFiles $installed) { return $installed }
    return $local
}

function Test-FsrFiles([string]$Dir) {
    foreach ($file in 'amd_fidelityfx_loader_dx12.dll', 'amd_fidelityfx_framegeneration_dx12.dll') {
        if (-not (Test-Path -LiteralPath (Join-Path $Dir $file) -PathType Leaf)) { return $false }
    }
    return $true
}

function Get-FsrDir([string]$Repo) {
    if ($env:VICTORY_FIDELITYFX_DIR) { return $env:VICTORY_FIDELITYFX_DIR }
    $local = Join-Path $Repo 'amd-sdk\FidelityFX\bin'
    if (Test-FsrFiles $local) { return $local }
    $appHome = if ($env:VICTORY_HOME) { $env:VICTORY_HOME } else { Join-Path $env:LOCALAPPDATA 'victory' }
    $installed = Join-Path $appHome 'amd-fidelityfx'
    if (Test-FsrFiles $installed) { return $installed }
    return $local
}

function Initialize-FsrFiles([string]$Name, [string]$FgType, [string]$Dir) {
    try {
        if (-not (Test-NeedsFsrFiles $Name $FgType) -or (Test-FsrFiles $Dir)) { return }
        Write-Host "Getting AMD's FSR 3 frame generation files (about 30 MB, once) ..."
        & (Join-Path $PSScriptRoot 'get-amd-fsr.ps1') -To $Dir
        if (-not (Test-FsrFiles $Dir)) { throw 'A FidelityFX DLL is missing.' }
    } catch { Write-Host "Continuing without the AMD frame generation files: $_" }
}

# Hardware-accelerated GPU scheduling: 'on', 'default' (not set; on in Windows 11), 'off', or '' (not read).
function Get-HagsState {
    try {
        $v = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' -Name HwSchMode -ErrorAction SilentlyContinue).HwSchMode
        $win11 = [Environment]::OSVersion.Version.Build -ge 22000
        if ($v -eq 2) { return 'on' }
        if ($null -eq $v) { if ($win11) { return 'default' } else { return 'off' } }
        return 'off'
    }
    catch { return '' }
}

# What the checks read: RAM Windows sees (MB), the memory in all that RAM and the page files can reach (MB; 0 not
# read), the page files' drives, the drive of %LOCALAPPDATA%, the game's drive ($GameDir), free MB of each drive, and
# GPU scheduling. The page files from the registry (PagingFiles): a set size reaches its largest size; one Windows
# manages (no sizes, 0 0, or ?:\) reaches 3x RAM, an eighth of its drive, or what is free, the least of them; never
# less than its size now. (Whether the game's drive is a spinning disk is not asked: Windows answers that through
# its storage WMI classes, over a second a drive, or a compiled call, a third of a second and more.)
function Get-LaunchReadings([string]$GameDir, [string]$CacheDir) {
    $r = @{ RamMB = [int64]0; CommitMB = [int64]0; PageDrives = @(); DataDrive = ''; GameDrive = ''; FreeMB = @{}; Hags = ''
        Cold = $null; OnBattery = $false; PowerSaver = $false }
    $free = {
        param($d)
        if (-not $r.FreeMB.ContainsKey($d)) {
            try { $i = [IO.DriveInfo]::new($d); $r.FreeMB[$d] = if ($i.IsReady) { [int64]($i.AvailableFreeSpace / 1MB) } else { [int64]-1 } }
            catch { $r.FreeMB[$d] = [int64]-1 }
        }
        $r.FreeMB[$d]
    }
    try {
        Add-Type -AssemblyName Microsoft.VisualBasic -ErrorAction Stop
        $r.RamMB = [int64]([Microsoft.VisualBasic.Devices.ComputerInfo]::new().TotalPhysicalMemory / 1MB)
    }
    catch { }
    try {
        $list = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management' -Name PagingFiles -ErrorAction Stop).PagingFiles
        $reach = [int64]0
        foreach ($entry in @($list)) {
            if ("$entry" -notmatch '^\s*(\S+?\.sys)\s*(\d+)?\s*(\d+)?') { continue }
            $path = $Matches[1]; $init = [int64]"0$($Matches[2])"; $max = [int64]"0$($Matches[3])"
            if ($path.StartsWith('?:')) { $path = $env:SystemDrive + $path.Substring(2) }
            $drive = ([IO.Path]::GetPathRoot($path)).ToUpper()
            if ($r.PageDrives -notcontains $drive) { $r.PageDrives += $drive }
            $now = [int64]0
            try { $now = [int64]([IO.FileInfo]::new($path).Length / 1MB) } catch { }
            $roomMB = [math]::Max([int64]0, [int64](& $free $drive))
            if ($max -gt 0) { $can = [math]::Min($max, $now + $roomMB) }
            else {
                $eighth = [int64]0
                try { $eighth = [int64]([IO.DriveInfo]::new($drive).TotalSize / 1MB / 8) } catch { }
                $can = [math]::Min([math]::Min(3 * $r.RamMB, $now + $roomMB), $(if ($eighth -gt 0) { $eighth } else { $now + $roomMB }))
            }
            $reach += [math]::Max($now, $can)
            $null = $init
        }
        if ($r.RamMB -gt 0) { $r.CommitMB = $r.RamMB + $reach }
    }
    catch { }
    try {
        $r.DataDrive = ([IO.Path]::GetPathRoot($env:LOCALAPPDATA)).ToUpper()
        $null = & $free $r.DataDrive
    }
    catch { }
    try {
        if ($GameDir) { $r.GameDrive = ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($GameDir))).ToUpper(); $null = & $free $r.GameDrive }
    }
    catch { }
    $r.Hags = Get-HagsState
    # Cold start: no pipeline library of the driver's yet (pipelines\host-pipelines.bin beside the shader cache, 1 MB
    # or more once a run has made some). $true, $false, or $null (no cache folder known). A new driver or a translator
    # change also makes pipelines again; neither is seen here.
    try {
        if ($CacheDir) {
            $lib = Join-Path $CacheDir 'pipelines\host-pipelines.bin'
            $r.Cold = -not ((Test-Path -LiteralPath $lib) -and ([IO.FileInfo]::new($lib).Length -ge 1MB))
        }
    }
    catch { }
    # On battery, or a power plan that saves power: GetSystemPowerStatus (through Windows Forms) and the active scheme
    # and Windows 11's power mode overlay in the registry. Power saver: a1841308-...; best power efficiency: 961cc777-...
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        $p = [System.Windows.Forms.SystemInformation]::PowerStatus
        $r.OnBattery = $p.PowerLineStatus -eq 'Offline' -and $p.BatteryChargeStatus -notmatch 'NoSystemBattery|Unknown'
    }
    catch { }
    try {
        $k = Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes' -ErrorAction Stop
        $overlay = if ($r.OnBattery) { $k.ActiveOverlayDcPowerScheme } else { $k.ActiveOverlayAcPowerScheme }
        $r.PowerSaver = "$($k.ActivePowerScheme)" -like 'a1841308-3541-4fab-bc81-f71556f20b4a' -or "$overlay" -like '961cc777-2547-4f9d-8174-7d86181b8a7a'
    }
    catch { }
    return $r
}

# The lines to show (none when all is well). $R: Get-LaunchReadings. $CardMB: the card's own memory (0 not read).
# $Card8On, $Card8How: whether the 8 GB profile is on and how to change that, e.g. '(-NoCard8GB turns it off)'.
function Format-LaunchChecks($R, [bool]$FrameGen, [int64]$CardMB, [bool]$Card8On, [string]$Card8How) {
    $lines = @()
    try {
        $gb = { param($mb) ([double]$mb / 1024).ToString('0.#', [Globalization.CultureInfo]::InvariantCulture) }
        if ($R.RamMB -gt 0 -and $R.RamMB -lt $checkRamMB) {
            $lines += "Memory: Windows sees $(& $gb $R.RamMB) GB of RAM, under 32 GB: the page file has to make up the rest: let RAM and page file reach about $checkCommitGB GB together, and expect more stutter than with 32 GB."
            if (Test-SmallRamWindows ($R.RamMB / 1024)) {
                $lines += '16 GB RAM profile: use PLAY_16GB.cmd (or add VICTORY_RAM16_PROFILE=1 in victory-settings.txt) for Series S, frame generation off and lower memory caps; keep a 40 GB page file on an SSD.'
            }
        }
        if ($R.CommitMB -gt 0 -and $R.CommitMB -lt $checkCommitMB) {
            $lines += "RAM and page file together reach only about $(& $gb $R.CommitMB) GB. The game alone commits about 28 GB at a load; Windows and other programs come on top, so RAM and page file together should reach about $checkCommitGB GB: make the page file at least $checkCommitGB GB less the RAM (here: $([math]::Ceiling(($checkCommitMB - $R.RamMB) / 1024)) GB), or let Windows manage it on a drive with 40 GB free."
        }
        foreach ($d in @(@($R.PageDrives) + @($R.DataDrive) + @($R.GameDrive) | Where-Object { $_ } | Select-Object -Unique)) {
            $mb = $R.FreeMB[$d]
            if ($null -eq $mb -or $mb -lt 0 -or $mb -ge $checkFreeMB) { continue }
            $what = @()
            if (@($R.PageDrives) -contains $d) { $what += 'the page file (it may need to grow)' }
            if ($R.DataDrive -eq $d) { $what += "the game's caches, saves and logs (%LOCALAPPDATA%)" }
            if ($R.GameDrive -eq $d) { $what += "the game's folder" }
            $lines += "Drive $($d.TrimEnd('\')) has only $(& $gb $mb) GB free, under 10 GB, and holds $($what -join ' and '): free at least 10 GB there."
        }
        if ($CardMB -gt 0 -and $CardMB -lt $card8BelowMB) {
            # The budget: about seven eighths of the card (Windows gave the game 10.5 GB of a 12 GB card here).
            $lines += "The card has $CardMB MB of its own memory, under 10 GB: the game's budget on it is about $([int64][math]::Floor($CardMB * 7 / 8)) MB, less what other programs hold. Expect textures to sharpen later and short stutters in busy scenes; close other programs that use the card, and DLSS Performance or the Series S profile (F1 menu) leave more room. The 8 GB profile is $(if ($Card8On) { 'on' } else { 'off' }) $Card8How."
        }
        if ($FrameGen -and $R.Hags -eq 'off') {
            $lines += 'Hardware-accelerated GPU scheduling is off: frame generation will not work until it is on (Settings > System > Display > Graphics).'
        }
        if ($R.OnBattery) {
            $lines += 'This PC runs on battery: plug it in (on battery the card and processor are held back).'
        }
        if ($R.PowerSaver) {
            $lines += 'Windows saves power (power saver, or best power efficiency): choose Best performance (Settings > System > Power & battery).'
        }
        if ($R.Cold -eq $true) { $lines += $coldStartLine }
    }
    catch { }
    return $lines   # callers wrap it in @(): none, one or more lines
}
