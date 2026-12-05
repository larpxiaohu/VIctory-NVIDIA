# Checks made before the game loads, for play-foxhound.ps1 and PLAY_FRAMEGEN.cmd check (dot-sourced by both): one
# line for each thing that is wrong, nothing when all is well; they never stop the start. The readings are quick
# (the registry and .NET, no WMI query; the card's memory below asks WMI once for the cards present) and never
# throw: a reading that fails is 0 or empty, and its check is left out.

# Below this much of the card's own memory (MB) the 8 GB profile is on (play-foxhound.ps1's $card8). The same limit
# is CARD8_BELOW_MB in apps\victory\src\play.rs (a test there reads this file).
$card8BelowMB = 10000
# Below this much physical RAM (MB, 20 GiB) automatic 16 GB RAM savings turn on (play-foxhound.ps1's $ram16Auto).
# The same limit is RAM16_BELOW_MB in apps\victory\src\play.rs (a test there reads this file).
$ram16BelowMB = 20480
# Minimum recommended Windows total commit limit (GB) on 16 GB PCs (<= 20 GB RAM).
$checkRam16CommitGB = 36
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

# Friendly commit-headroom advisory for 16 GB PCs (total physical RAM <= 20 GB) whose Windows total commit limit
# (RAM + page file, TotalVirtualMemorySize) is below 36 GB.
function Get-Ram16CommitAdvisory([double]$TotalRamGB, [double]$CommitLimitGB) {
    if ($TotalRamGB -le 0 -or $TotalRamGB -gt 20) { return '' }
    if ($CommitLimitGB -le 0 -or $CommitLimitGB -ge $checkRam16CommitGB) { return '' }
    $ramText = $TotalRamGB.ToString('0.#', [Globalization.CultureInfo]::InvariantCulture)
    $commitText = $CommitLimitGB.ToString('0.#', [Globalization.CultureInfo]::InvariantCulture)
    return "16 GB RAM commit headroom: Windows sees $ramText GB RAM with a $commitText GB total commit limit (under $checkRam16CommitGB GB). Set a 24-32 GB page file on an SSD and close browsers or background apps before starting to avoid out-of-memory crashes."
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
# Virtual or software display adapters that must not beat a real graphics card unless explicitly named.
function Test-VirtualCard([string]$Name) {
    if (-not $Name) { return $false }
    return $Name -match 'Microsoft Basic (?:Display|Render)|Virtual Display|Parsec|Citrix|VMware|Remote Display|IddSample|RDPDD|(?:Meta|Oculus) Virtual'
}

# Integrated GPUs (AMD Ryzen iGPU, Intel UHD/Iris/Arc iGPU) that must yield to a discrete GPU on hybrid laptops
# and desktops unless VICTORY_ADAPTER explicitly selects them (or no discrete GPU is present).
function Test-IntegratedCard([string]$Name) {
    if (-not $Name) { return $false }
    if (Test-VirtualCard $Name) { return $true }
    if ($Name -match 'NVIDIA|GeForce|Quadro|TITAN|Tesla|Radeon(?:\(TM\))?\s+(?:RX|PRO|VII|R[579]\b|Instinct)|Arc(?:\(TM\))?\s+[AB]\d{3}\b') { return $false }
    return ($Name -match '^AMD\s+Radeon(?:\(TM\))?\s+Graphics\b') -or
        ($Name -match 'Radeon(?:\(TM\))?\s+(?:\d{3}M|80[56]0S|Vega\s*\d+\s*Graphics|R[234567]\s+Graphics)\b') -or
        ($Name -match 'Intel(?:\(R\))?\s+(?:(?:UHD|Iris|HD)\s+)?Graphics\b') -or
        ($Name -match 'Intel(?:\(R\))?\s+Arc(?:\(TM\))?\s+(?:Graphics\b|1[34]0[VT]\b)')
}

# Pure, atomic selection of one GPU record (Name, DedicatedMB, DriverVersion, HasMonitor, IsIntegrated) from a list
# of adapter candidates. Guarantees Name, VRAM, and DriverVersion always come from the SAME adapter:
# 1. VICTORY_ADAPTER ($Named) substring match wins across all adapters.
# 2. Discrete GPUs strictly beat integrated GPUs even when an iGPU has >=2 GB BIOS UMA and the laptop display on it.
# 3. Among multiple discrete GPUs, the first with >=2 GB (or capped -1) and a monitor attached wins (desktop dual-dGPU).
# 4. Otherwise the adapter with the most dedicated VRAM wins (capped 32-bit DWORD -1 ranks as >=4096 MB, never below an iGPU).
function Select-BestCard($Candidates, [string]$Named = '', [int64]$SmiMB = 0) {
    $norm = @()
    $idx = 0
    foreach ($c in @($Candidates)) {
        if ($null -eq $c) { continue }
        $n = "$($c.Name)".Trim()
        if (-not $n) { continue }
        $mb = if ($null -ne $c.DedicatedMB) { [int64]$c.DedicatedMB } else { [int64]0 }
        $drv = if ($null -ne $c.DriverVersion) { "$($c.DriverVersion)".Trim() } else { '' }
        $mon = [bool]$c.HasMonitor
        $norm += [pscustomobject]@{ Name = $n; DedicatedMB = $mb; DriverVersion = $drv; HasMonitor = $mon; Index = $idx }
        $idx++
    }
    if ($norm.Count -eq 0) { return $null }
    if ($SmiMB -gt 0) {
        $nv = @($norm | Where-Object { $_.Name -match 'NVIDIA|GeForce|Quadro|RTX|TITAN' })
        if ($nv.Count -eq 1 -and $nv[0].DedicatedMB -le 0) { $nv[0].DedicatedMB = $SmiMB }
    }
    $Named = "$Named".Trim()
    $win = $null
    if ($Named) {
        $win = $norm | Where-Object { $_.Name -like "*$Named*" } | Select-Object -First 1
    }
    if (-not $win) {
        $hw = @($norm | Where-Object { -not (Test-VirtualCard $_.Name) })
        if ($hw.Count -eq 0) { $hw = $norm }
        $discrete = @($hw | Where-Object {
            (-not (Test-IntegratedCard $_.Name)) -and
            ($_.DedicatedMB -ge 2048 -or $_.DedicatedMB -eq -1 -or $_.Name -match 'NVIDIA|GeForce|Quadro|TITAN|Radeon(?:\(TM\))?\s+(?:RX|PRO|VII)|Arc(?:\(TM\))?\s+[AB]\d{3}\b')
        })
        $pool = if ($discrete.Count -gt 0) { $discrete } else { $hw }
        if ($pool.Count -gt 1) {
            $win = $pool | Where-Object { ($_.DedicatedMB -ge 2048 -or $_.DedicatedMB -eq -1) -and $_.HasMonitor } | Select-Object -First 1
        }
        if (-not $win) {
            $win = $pool | Sort-Object `
                @{ Expression = { if ($_.DedicatedMB -gt 0) { $_.DedicatedMB } elseif ($_.DedicatedMB -eq -1) { [int64]4096 } else { [int64]0 } }; Descending = $true },
                @{ Expression = { if ($_.Name -match 'NVIDIA|GeForce|Quadro|RTX|TITAN') { 1 } else { 0 } }; Descending = $true },
                @{ Expression = { if ($_.HasMonitor) { 1 } else { 0 } }; Descending = $true },
                @{ Expression = { $_.Index }; Descending = $false } | Select-Object -First 1
        }
    }
    if (-not $win) { return $null }
    return [pscustomobject]@{
        Name = [string]$win.Name
        DedicatedMB = if ($win.DedicatedMB -gt 0) { [int64]$win.DedicatedMB } else { [int64]0 }
        DriverVersion = [string]$win.DriverVersion
        HasMonitor = [bool]$win.HasMonitor
        IsIntegrated = [bool](Test-IntegratedCard $win.Name)
    }
}

# Atomically resolves (Name, DedicatedMB, DriverVersion, HasMonitor, IsIntegrated) for the single card the game
# will run on. Reads the display adapter registry keys and Win32_VideoController once so callers never mix one
# adapter's name/driver with another adapter's VRAM on hybrid iGPU + dGPU systems.
function Get-SelectedCard([string]$Named = '') {
    try {
        $own = @{}
        $regVer = @{}
        $class = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
        foreach ($key in Get-ChildItem $class -ErrorAction SilentlyContinue) {
            if ($key.PSChildName -notmatch '^\d{4}$') { continue }
            $p = Get-ItemProperty $key.PSPath -ErrorAction SilentlyContinue
            if (-not $p -or -not $p.DriverDesc) { continue }
            $desc = "$($p.DriverDesc)".Trim()
            if ($p.DriverVersion -and -not $regVer.ContainsKey($desc)) { $regVer[$desc] = "$($p.DriverVersion)".Trim() }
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
            if (-not $own.ContainsKey($desc) -or $mb -gt $own[$desc]) { $own[$desc] = $mb }
        }
        # Only cards present now (old drivers' keys stay in the registry).
        $vc = @(Get-CimInstance Win32_VideoController -OperationTimeoutSec 3 -ErrorAction SilentlyContinue)
        $candidates = @()
        foreach ($c in $vc) {
            $n = "$($c.Name)".Trim()
            if (-not $n) { continue }
            $mb = [int64]0
            if ($own.ContainsKey($n)) { $mb = $own[$n] }
            elseif ($c.AdapterRAM -and [uint64]$c.AdapterRAM -gt 0) {
                $rMb = [int64][math]::Floor([uint64]$c.AdapterRAM / 1MB)
                $mb = if ($rMb -ge 4095) { [int64]-1 } else { $rMb }
            }
            $drv = if ("$($c.DriverVersion)".Trim()) { "$($c.DriverVersion)".Trim() } elseif ($regVer.ContainsKey($n)) { $regVer[$n] } else { '' }
            $mon = [bool]($c.CurrentHorizontalResolution -and [int]$c.CurrentHorizontalResolution -gt 0)
            $candidates += [pscustomobject]@{ Name = $n; DedicatedMB = $mb; DriverVersion = $drv; HasMonitor = $mon }
        }
        $needSmi = ($candidates.Count -eq 0) -or (@($candidates | Where-Object { $_.Name -match 'NVIDIA|GeForce|Quadro|RTX|TITAN' -and $_.DedicatedMB -le 0 }).Count -gt 0)
        $smi = if ($needSmi) { Get-SmiMB } else { [int64]0 }
        $selected = Select-BestCard $candidates $Named $smi
        if ($selected) { return $selected }
        if ($smi -gt 0) {
            return [pscustomobject]@{ Name = ''; DedicatedMB = $smi; DriverVersion = ''; HasMonitor = $false; IsIntegrated = $false }
        }
    }
    catch { }
    return $null
}

# The card's own memory in MB (or its name with -NameOnly), or 0 / '' where it cannot be read.
# Delegates to Get-SelectedCard so -NameOnly and VRAM always refer to the exact same adapter.
function Get-CardOwnMB([string]$Named, [switch]$NameOnly) {
    try {
        $card = Get-SelectedCard $Named
        if ($NameOnly) {
            if ($card -and $card.Name) { return [string]$card.Name }
            return ''
        }
        if ($card -and $card.DedicatedMB -gt 0) { return [int64]$card.DedicatedMB }
    }
    catch { }
    if ($NameOnly) { return '' }
    return [int64]0
}

# Unknown adapters keep the existing launcher defaults.
function Test-CardWithoutDlss([string]$Name) {
    return $Name -match 'Radeon|\bAMD\b|Intel|GeForce GTX|GeForce GT\s'
}

# An AMD Radeon card, by adapter name (Darner `8796899`, GPL-3.0-or-later).
function Test-AmdCard([string]$Name) {
    return [bool]($Name -and ($Name -match 'Radeon|^AMD\s|\bAMD\b'))
}

# An AMD RDNA 2 / 3 / 3.5 (e.g. Radeon 8060S, 890M) / 4 card that can use AMD's
# PC FidelityFX FSR 4 / FSR 3.1 upscaler and FSR 4 / FSR 3 frame generation
# (Darner PR #53 `5345be7`/`295621e`, GPL-3.0-or-later).
function Test-AmdFsr4Card([string]$Name) {
    if (-not (Test-AmdCard $Name)) { return $false }
    $clean = ($Name.ToUpperInvariant() -replace '[^A-Z0-9]+', ' ').Trim()
    $words = @($clean -split '\s+')
    for ($i = 0; $i -lt ($words.Count - 1); $i++) {
        if ($words[$i] -eq 'RX' -and $words[$i + 1] -match '^[679]\d{3}$') { return $true }
    }
    foreach ($w in $words) {
        if ($w -match '^80\d{2}S$' -or $w -match '^8\d{2}M$') { return $true }
    }
    return $false
}

function Test-NeedsFsrFiles([string]$Name, [string]$FgType) {
    if ($FgType -in 'fsr', 'fsr4' -or (Test-CardWithoutDlss $Name)) { return $true }
    if ($FgType -eq 'dlss' -or $FgType -eq 'vfg' -or $Name -notmatch 'NVIDIA|GeForce|Quadro') { return $false }
    # Match streamline::dlss_framegen_card, including workstation cards.
    return $Name -match 'Quadro' -or $Name -notmatch ' Ada|Blackwell|RTX PRO|RTX\s*(40|50)\d\d(?!\d)'
}

# NVIDIA VFG (`nvidia-vfx` 0.2.0.0) only ships Ada/Blackwell models, so `auto` on RTX 20/30 must NOT
# hijack to VFG; it keeps the DLSS-G probe (for user-modified SDK DLLs / MFG Unlocker) + AMD FSR 3 fallback.
# Explicit `vfg` in F1 / `-FgType vfg` remains available.
function Test-VfgAutoCard([string]$Name) {
    $null = $Name
    return $false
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

function Test-PcFsrFiles([string]$Dir) {
    if (-not (Test-FsrFiles $Dir)) { return $false }
    return (Test-Path -LiteralPath (Join-Path $Dir 'amd_fidelityfx_upscaler_dx12.dll') -PathType Leaf)
}

function Get-FsrDir([string]$Repo, [switch]$IncludeUpscaler) {
    if ($env:VICTORY_FIDELITYFX_DIR) { return $env:VICTORY_FIDELITYFX_DIR }
    $check = if ($IncludeUpscaler) { { param($d) Test-PcFsrFiles $d } } else { { param($d) Test-FsrFiles $d } }
    $local = Join-Path $Repo 'amd-sdk\FidelityFX\bin'
    if (& $check $local) { return $local }
    $appHome = if ($env:VICTORY_HOME) { $env:VICTORY_HOME } else { Join-Path $env:LOCALAPPDATA 'victory' }
    $installed = Join-Path $appHome 'amd-fidelityfx'
    if (& $check $installed) { return $installed }
    return $local
}

function Initialize-FsrFiles([string]$Name, [string]$FgType, [string]$Dir) {
    try {
        if (-not (Test-NeedsFsrFiles $Name $FgType)) { return }
        $needUpscaler = ($FgType -eq 'fsr4') -or (Test-AmdFsr4Card $Name)
        $have = if ($needUpscaler) { Test-PcFsrFiles $Dir } else { Test-FsrFiles $Dir }
        if ($have) { return }
        Write-Host "Getting AMD's FidelityFX FSR 3.1 / FSR 4 upscaler and frame generation files (about 85 MB, once) ..."
        & (Join-Path $PSScriptRoot 'get-amd-fsr.ps1') -To $Dir
        $ok = if ($needUpscaler) { Test-PcFsrFiles $Dir } else { Test-FsrFiles $Dir }
        if (-not $ok) { throw 'A FidelityFX DLL is missing.' }
    } catch { Write-Host "Continuing without the AMD FidelityFX files: $_" }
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
    $r = @{ RamMB = [int64]0; CommitMB = [int64]0; TotalCommitMB = [int64]0; PageDrives = @(); DataDrive = ''; GameDrive = ''; FreeMB = @{}; Hags = ''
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
        $os = Get-CimInstance Win32_OperatingSystem -OperationTimeoutSec 3 -ErrorAction Stop
        if ($os -and $os.TotalVirtualMemorySize -gt 0) {
            $r.TotalCommitMB = [int64]([math]::Floor([double]$os.TotalVirtualMemorySize / 1024))
        }
        if (-not $r.RamMB -and $os -and $os.TotalVisibleMemorySize -gt 0) {
            $r.RamMB = [int64]([math]::Floor([double]$os.TotalVisibleMemorySize / 1024))
        }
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
        $commitLimitMB = if ($R.TotalCommitMB -gt 0 -and $R.CommitMB -gt 0) {
            [math]::Min([int64]$R.TotalCommitMB, [int64]$R.CommitMB)
        } elseif ($R.TotalCommitMB -gt 0) {
            [int64]$R.TotalCommitMB
        } else {
            [int64]$R.CommitMB
        }
        $ram16CommitLine = Get-Ram16CommitAdvisory ($R.RamMB / 1024) ($commitLimitMB / 1024)
        if ($ram16CommitLine) { $lines += $ram16CommitLine }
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

# Reads recorded 64-hex lowercase shader keys from <cache>\pipelines\preloaded-keys.txt (deduplicated).
function Read-PreloadedShaderKeys([string]$PreloadedFile) {
    $keys = New-Object System.Collections.Generic.List[string]
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::Ordinal)
    try {
        if (-not $PreloadedFile -or -not (Test-Path -LiteralPath $PreloadedFile -PathType Leaf)) { return @() }
        $text = [IO.File]::ReadAllText($PreloadedFile, [Text.Encoding]::UTF8)
        if ($text.Length -gt 0 -and [int]$text[0] -eq 0xFEFF) { $text = $text.Substring(1) }
        foreach ($raw in ($text -split '\r?\n')) {
            $t = "$raw".Trim()
            if ($t -match '^[0-9a-fA-F]{64}$') {
                $low = $t.ToLowerInvariant()
                if ($seen.Add($low)) { $keys.Add($low) }
            }
        }
    }
    catch { }
    return @($keys)
}

# Queries `victory.exe shader-key` (<50 ms, no game launch) using the user's victory-settings.txt and cache dir.
# Never throws; returns @{ Ok; Hash; Short; LegacyHits; Error }.
function Get-ShaderKey([string]$VictoryExe, [string]$SettingsFile, [string]$Repo = '', [string]$CacheDir = '', [switch]$ProbeCache) {
    $out = @{ Ok = $false; Hash = ''; Short = ''; LegacyHits = 0; Error = '' }
    try {
        if (-not $VictoryExe -or -not (Test-Path -LiteralPath $VictoryExe -PathType Leaf)) {
            $out.Error = 'victory.exe not built yet'
            return $out
        }
        $argStr = 'shader-key'
        if ($SettingsFile) { $argStr += " --settings `"$SettingsFile`"" }
        if ($ProbeCache) { $argStr += ' --probe-cache' }
        $psi = [Diagnostics.ProcessStartInfo]::new($VictoryExe, $argStr)
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        if ($Repo -and (Test-Path -LiteralPath $Repo -PathType Container)) { $psi.WorkingDirectory = $Repo }
        if ($CacheDir) { $psi.EnvironmentVariables['VICTORY_CACHE_DIR'] = $CacheDir }
        $p = [Diagnostics.Process]::Start($psi)
        $stdoutTask = $p.StandardOutput.ReadToEndAsync()
        $stderrTask = $p.StandardError.ReadToEndAsync()
        if (-not $p.WaitForExit(5000)) {
            try { $p.Kill() } catch { }
            $out.Error = 'victory.exe shader-key timed out'
            return $out
        }
        $stdout = $stdoutTask.Result
        $stderr = $stderrTask.Result
        foreach ($line in ("$stdout" -split '\r?\n')) {
            $t = "$line".Trim()
            if ($t -match '^[0-9a-fA-F]{64}$') {
                $out.Hash = $t.ToLowerInvariant()
                $out.Short = $out.Hash.Substring(0, 8)
            }
            elseif ($t -match '^legacy_hits=(\d+)$') {
                $out.LegacyHits = [int]$Matches[1]
            }
        }
        if ($p.ExitCode -eq 0 -and $out.Hash) {
            $out.Ok = $true
        } else {
            $msg = "$stderr".Trim()
            $out.Error = if ($msg) { $msg } else { "victory.exe shader-key exited with code $($p.ExitCode)" }
        }
    }
    catch { $out.Error = $_.Exception.Message }
    return $out
}

# Compares a 64-hex shader key against <CacheDir>\pipelines\preloaded-keys.txt.
# States: UpToDate | Changed | NotPreloaded | Unknown. Pure and self-testable.
function Get-ShaderPreloadStatus([string]$Hash, [string]$CacheDir, [int]$LegacyHits = 0, [string]$Reason = '') {
    $preloadedFile = if ($CacheDir) { Join-Path $CacheDir 'pipelines\preloaded-keys.txt' } else { '' }
    if (-not $Hash -or $Hash -notmatch '^[0-9a-fA-F]{64}$') {
        $detail = if ($Reason) { $Reason } else { 'Build victory.exe first to check shader cache status.' }
        return @{
            State = 'Unknown'; Hash = ''; Short = ''; PreloadedFile = $preloadedFile; PreloadedCount = 0
            LegacyWarm = $false; Summary = 'Shaders: status unavailable'; Detail = $detail; CheckLine = ''
        }
    }
    $hashLow = $Hash.ToLowerInvariant()
    $short = $hashLow.Substring(0, 8)
    $recorded = @(Read-PreloadedShaderKeys $preloadedFile)
    if ($recorded -contains $hashLow) {
        $suffix = if ($recorded.Count -eq 1) { '1 profile recorded' } else { "$($recorded.Count) profiles recorded" }
        return @{
            State = 'UpToDate'; Hash = $hashLow; Short = $short; PreloadedFile = $preloadedFile; PreloadedCount = $recorded.Count
            LegacyWarm = $false
            Summary = "Shaders: Preloaded & up to date (hash $short)"
            Detail = "Preloaded shader cache matches this build and current settings ($suffix)."
            CheckLine = ''
        }
    }
    if ($recorded.Count -gt 0) {
        return @{
            State = 'Changed'; Hash = $hashLow; Short = $short; PreloadedFile = $preloadedFile; PreloadedCount = $recorded.Count
            LegacyWarm = $false
            Summary = "Shaders changed since last preload (hash $short)"
            Detail = 'Shaders changed since last preload - click Preload Shaders to avoid in-game stutters.'
            CheckLine = "Shaders changed since last preload (hash $short): click Preload Shaders (or run PLAY_FRAMEGEN.cmd preload) to avoid in-game stutters."
        }
    }
    $legacyWarm = $LegacyHits -gt 0
    if ($legacyWarm) {
        return @{
            State = 'NotPreloaded'; Hash = $hashLow; Short = $short; PreloadedFile = $preloadedFile; PreloadedCount = 0
            LegacyWarm = $true
            Summary = "Shaders: Warm cache found, not stamped yet (hash $short)"
            Detail = 'Existing shader cache entries match this build (from before preloaded-keys.txt). Click Preload Shaders once to record it, or Play.'
            CheckLine = ''
        }
    }
    return @{
        State = 'NotPreloaded'; Hash = $hashLow; Short = $short; PreloadedFile = $preloadedFile; PreloadedCount = 0
        LegacyWarm = $false
        Summary = "Shaders not preloaded for this build (hash $short)"
        Detail = 'Shaders not preloaded for this build - click Preload Shaders (recommended once) or Play.'
        CheckLine = "Shaders not preloaded for this build (hash $short): click Preload Shaders (recommended once) or Play."
    }
}

# Resolves VICTORY_CACHE_DIR from victory-settings.txt / env, runs `victory.exe shader-key`, and returns the status.
function Get-ShaderCacheStatus([string]$Repo, [string]$SettingsFile = '', [string]$CacheNamed = '', [string]$VictoryExe = '') {
    $cacheEff = if ($CacheNamed) { $CacheNamed } else { $env:VICTORY_CACHE_DIR }
    try {
        if ($SettingsFile -and (Test-Path -LiteralPath $SettingsFile -PathType Leaf)) {
            foreach ($line in [IO.File]::ReadAllLines($SettingsFile)) {
                if ($line -match '^\s*VICTORY_CACHE_DIR\s*=(.*)$') {
                    $v = $Matches[1].Trim()
                    $cacheEff = if ($v) { $v } else { $env:VICTORY_CACHE_DIR }
                }
            }
        }
    }
    catch { }
    $cacheDir = Get-CacheDir $cacheEff $Repo
    $exePath = if ($VictoryExe) { $VictoryExe } elseif ($Repo) { Join-Path $Repo 'target\release\victory.exe' } else { '' }
    $preloadedFile = if ($cacheDir) { Join-Path $cacheDir 'pipelines\preloaded-keys.txt' } else { '' }
    $needLegacyProbe = $false
    if ($cacheDir -and (@(Read-PreloadedShaderKeys $preloadedFile).Count -eq 0)) {
        $knownShaders = Join-Path $cacheDir 'pipelines\known-shaders.bin'
        if (Test-Path -LiteralPath $knownShaders -PathType Leaf) { $needLegacyProbe = $true }
    }
    $k = Get-ShaderKey -VictoryExe $exePath -SettingsFile $SettingsFile -Repo $Repo -CacheDir $cacheDir -ProbeCache:$needLegacyProbe
    $st = Get-ShaderPreloadStatus -Hash $k.Hash -CacheDir $cacheDir -LegacyHits $k.LegacyHits -Reason $k.Error
    $st.CacheDir = $cacheDir
    $st.Error = $k.Error
    return $st
}
