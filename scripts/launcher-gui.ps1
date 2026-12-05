# Xiaohu Launcher: Xiaohu-Launcher.cmd starts this. A WPF window (Windows PowerShell 5.1 and PowerShell 7, nothing
# to install, no compiled code) for what PLAY_FRAMEGEN.cmd, PLAY_16GB.cmd and REPORT.cmd do in a console. ASCII only.
#
#   PLAY      starts PLAY_FRAMEGEN.cmd <mode> (or PLAY_16GB.cmd) in its own console window: that .cmd's handling of the
#             F1 menu's restart marker (%LOCALAPPDATA%\victory\menu-restarted.txt), VICTORY_MENU_RESTART,
#             VICTORY_REPORT_DETAILS and its choice of pwsh stay exactly as they are, and its messages still show.
#   THIS PC   read in the background when the window opens (scripts\launch-checks.ps1, scripts\cpu-check.ps1, and
#             play-gta6-framegen.ps1's way of finding the game folder), with a recommended mode.
#   SETTINGS  an editor for victory-settings.txt that always writes it beside PLAY_FRAMEGEN.cmd, under that name, as
#             plain UTF-8 without a byte-order mark and with CRLF line ends; the F1 menu's lines are kept.
#   REPORT    scripts\report.ps1 run as REPORT.cmd runs it, its text shown with a Copy button.
# The last mode chosen is kept in launcher.ini beside PLAY_FRAMEGEN.cmd (not in victory-settings.txt: every
# VICTORY_ line there goes to the game as a switch and into each log's first line).
#
#   scripts\launcher-gui.ps1                         the window
#   scripts\launcher-gui.ps1 -SelfTest               builds the window, fills every panel, tests the settings file on a
#                                                    TEMP copy; never shows the window or starts the game; exit 0 = ok
#   scripts\launcher-gui.ps1 -SelfTest -Preview x.png  also renders the window off-screen into x.png
param(
    [switch]$SelfTest,
    [string]$Preview = '',
    # With -Preview: the window's size in pixels at 100 % (960x520 is a 1920x1080 screen at 200 %).
    [string]$PreviewSize = '1200x800',
    [ValidateSet('Play', 'Settings', 'Report', 'Help')][string]$PreviewPage = 'Play',
    # With -SelfTest: leave the report run out (it reads the newest log; it never saves or touches the clipboard).
    [switch]$NoReport,
    # Tests only: the real window, shown off-screen without taking the focus, closed after this many seconds; prints what
    # it read (exit 0 when This PC was read).
    [int]$CloseAfter = 0
)
$ErrorActionPreference = 'Stop'
$scripts = $PSScriptRoot
$repo = Split-Path $scripts -Parent

# WPF needs a single-threaded apartment (Xiaohu-Launcher.cmd passes -STA; started otherwise, start again with it).
if ([Threading.Thread]::CurrentThread.GetApartmentState() -ne [Threading.ApartmentState]::STA) {
    $self = [Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
    $again = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-STA', '-File', $PSCommandPath)
    if ($SelfTest) { $again += '-SelfTest' }
    if ($Preview) { $again += @('-Preview', $Preview, '-PreviewSize', $PreviewSize, '-PreviewPage', $PreviewPage) }
    if ($NoReport) { $again += '-NoReport' }
    if ($CloseAfter) { $again += @('-CloseAfter', $CloseAfter) }
    & $self @again
    exit $LASTEXITCODE
}

function Show-Fatal([string]$Text) {
    try {
        $dir = Join-Path $env:LOCALAPPDATA 'victory\logs'
        New-Item -ItemType Directory -Force $dir | Out-Null
        [IO.File]::WriteAllText((Join-Path $dir 'launcher-error.txt'), $Text, (New-Object Text.UTF8Encoding($false)))
    } catch { }
    Write-Host $Text
    if (-not $SelfTest) {
        try { [void][System.Windows.MessageBox]::Show($Text, 'Xiaohu Launcher') } catch { }
    }
}

try {
    Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase
    try { Add-Type -AssemblyName System.Xaml } catch { }
} catch {
    Show-Fatal "The launcher window needs WPF (part of Windows), which could not be loaded: $($_.Exception.Message)`r`nPLAY_FRAMEGEN.cmd still works."
    exit 1
}

# ---- Files and names --------------------------------------------------------------------------------------------

$SettingsName = 'victory-settings.txt'
# The folder the settings file belongs in: PLAY_FRAMEGEN.cmd's (play-foxhound.ps1 reads <repo>\victory-settings.txt).
# Only the self-test points it elsewhere (a TEMP copy).
$script:SettingsDir = $repo
$IniName = 'launcher.ini'

# Names the F1 menu writes (crates\victory-gpu\src\host\menu.rs ITEMS, read from there when it is here), to tell its
# lines from switches put in by hand. Only a label: every line is kept either way.
$F1Vars = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
foreach ($v in @('VICTORY_AMBIENT', 'VICTORY_AMBIENT_AIR', 'VICTORY_AMBIENT_SPECULAR', 'VICTORY_DLSS_PRESET', 'VICTORY_DS5_ICONS',
        'VICTORY_DS5_TRIGGERS', 'VICTORY_EARLY_DEPTH', 'VICTORY_FPS_LINE', 'VICTORY_FULLSCREEN', 'VICTORY_HW_RT', 'VICTORY_IME_ENGLISH',
        'VICTORY_KBM_AUTO_MODE', 'VICTORY_KBM_MODES', 'VICTORY_LEAVE_OUT', 'VICTORY_MNK', 'VICTORY_MOUSE_CAPTURE', 'VICTORY_PANEL',
        'VICTORY_REFLEX_FPS', 'VICTORY_VFG_QUALITY', 'VICTORY_WATER_LIGHT', 'VICTORY_MFG_UNLOCKER')) { [void]$F1Vars.Add($v) }
try {
    $menuRs = Join-Path $repo 'crates\victory-gpu\src\host\menu.rs'
    if (Test-Path -LiteralPath $menuRs) {
        foreach ($m in [regex]::Matches([IO.File]::ReadAllText($menuRs), 'var: "(VICTORY_[A-Z0-9_]+)"')) { [void]$F1Vars.Add($m.Groups[1].Value) }
    }
} catch { }

# A game folder holds the executable and its data (play-gta6-framegen.ps1's Test-GameDir, the same test).
function Test-GameDir([string]$d) {
    try {
        if (-not $d -or -not (Test-Path -LiteralPath (Join-Path $d 'game_scarlett_master.exe'))) { return $false }
        return (Test-Path -LiteralPath (Join-Path $d 'shaders.rpf')) -or (Test-Path -LiteralPath (Join-Path $d 'MicrosoftGame.config'))
    } catch { return $false }
}

# game_dir.txt as play-gta6-framegen.ps1 writes it when it asks: the whole path, UTF-8 without a byte-order mark.
function Save-GameDir([string]$Dir, [string]$Folder) {
    if (-not (Test-GameDir $Folder)) { return '' }
    $full = (Resolve-Path -LiteralPath $Folder).Path
    [IO.File]::WriteAllText((Join-Path $Dir 'game_dir.txt'), $full, (New-Object Text.UTF8Encoding($false)))
    return $full
}

# ---- victory-settings.txt ---------------------------------------------------------------------------------------
# Lines as play-foxhound.ps1 reads them: ^\s*(VICTORY_[A-Z0-9_]+)\s*=(.*)$ (its -match, so any case), the value
# trimmed, the last line of a name wins, an empty value unsets the switch. Every other line (the F1 menu's comment,
# notes) is kept as it is.

function ConvertTo-SettingEntry([string]$Line) {
    if ($Line -match '^\s*(VICTORY_[A-Z0-9_]+)\s*=(.*)$') {
        return [pscustomobject]@{ Kind = 'setting'; Name = $Matches[1]; Value = $Matches[2].Trim(); Raw = $Line; Changed = $false }
    }
    return [pscustomobject]@{ Kind = 'text'; Name = ''; Value = ''; Raw = $Line; Changed = $false }
}

# The file's lines (an empty list where there is no file); $Info gets Bom/Exists.
function Read-SettingsFile([string]$Path, [hashtable]$Info = @{}) {
    $list = New-Object System.Collections.ArrayList
    $Info.Bom = $false; $Info.Exists = $false
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        $Info.Exists = $true
        $bytes = [IO.File]::ReadAllBytes($Path)
        $start = 0
        if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) { $start = 3; $Info.Bom = $true }
        $text = (New-Object Text.UTF8Encoding($false)).GetString($bytes, $start, $bytes.Length - $start)
        $lines = @($text -split "`n")
        if ($lines.Count -and $lines[$lines.Count - 1] -eq '') { $lines = @($lines | Select-Object -First ($lines.Count - 1)) }
        foreach ($l in $lines) { [void]$list.Add((ConvertTo-SettingEntry ($l -replace "`r", ''))) }
    }
    return , $list
}

# Writes the lines back: only ever a file named exactly victory-settings.txt, plain UTF-8 (no byte-order mark), CRLF.
# Through a file beside it, so a failed write never leaves half a file.
function Write-SettingsFile([string]$Path, $Entries) {
    if ([IO.Path]::GetFileName($Path) -cne $SettingsName) { throw "refusing to write '$Path': the settings file is named $SettingsName" }
    $sb = New-Object Text.StringBuilder
    foreach ($e in $Entries) {
        $line = if ($e.Kind -eq 'setting' -and $e.Changed) { "$($e.Name)=$($e.Value)" } else { $e.Raw }
        [void]$sb.Append($line).Append("`r`n")
    }
    $tmp = Join-Path ([IO.Path]::GetDirectoryName($Path)) 'victory-settings.launcher-tmp.txt'
    [IO.File]::WriteAllText($tmp, $sb.ToString(), (New-Object Text.UTF8Encoding($false)))
    try {
        if (Test-Path -LiteralPath $Path) { [IO.File]::Replace($tmp, $Path, [NullString]::Value) } else { [IO.File]::Move($tmp, $Path) }
    } catch {
        [IO.File]::Copy($tmp, $Path, $true)
        Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
    }
}

# NAME=value set: the last line of that name changed in place (where the game looks), earlier ones of it removed;
# a new name goes at the end.
function Set-SettingEntry($Entries, [string]$Name, [string]$Value) {
    $Name = $Name.ToUpperInvariant()
    $at = @(for ($i = 0; $i -lt $Entries.Count; $i++) { if ($Entries[$i].Kind -eq 'setting' -and $Entries[$i].Name -ieq $Name) { $i } })
    if ($at.Count) {
        $last = $Entries[$at[$at.Count - 1]]
        $last.Name = $Name; $last.Value = $Value; $last.Changed = $true
        for ($k = $at.Count - 2; $k -ge 0; $k--) { $Entries.RemoveAt($at[$k]) }
        return 'changed'
    }
    [void]$Entries.Add([pscustomobject]@{ Kind = 'setting'; Name = $Name; Value = $Value; Raw = ''; Changed = $true })
    return 'added'
}

# One line removed: the one written as $Raw (else the last of $Name).
function Remove-SettingEntry($Entries, [string]$Raw, [string]$Name) {
    for ($i = $Entries.Count - 1; $i -ge 0; $i--) {
        if ($Entries[$i].Kind -eq 'setting' -and $Entries[$i].Raw -ceq $Raw -and $Raw) { $Entries.RemoveAt($i); return $true }
    }
    for ($i = $Entries.Count - 1; $i -ge 0; $i--) {
        if ($Entries[$i].Kind -eq 'setting' -and $Entries[$i].Name -ieq $Name) { $Entries.RemoveAt($i); return $true }
    }
    return $false
}

# One typed or pasted line: Ok with Name/Value/Notes, or not Ok with Why. Forgiving where the meaning is clear (cmd's
# "set", PowerShell's "$env:", quotes, lower case), strict where it is not.
function ConvertFrom-SettingLine([string]$Line) {
    $l = "$Line".Trim(); $notes = @()
    if ($l -match '^set\s+(.+)$') { $l = $Matches[1].Trim(); $notes += "'set' taken off" }
    if ($l -match '^\$env:(.+)$') { $l = $Matches[1].Trim(); $notes += "'`$env:' taken off" }
    if ($l.Length -ge 2 -and $l.StartsWith('"') -and $l.EndsWith('"')) { $l = $l.Substring(1, $l.Length - 2).Trim() }
    $i = $l.IndexOf('=')
    if ($i -lt 0) { return @{ Ok = $false; Why = "no '=' in it: write NAME=value" } }
    $name = $l.Substring(0, $i).Trim(); $value = $l.Substring($i + 1).Trim()
    if (-not $name) { return @{ Ok = $false; Why = 'no name before the =' } }
    if ($name -notmatch '^[A-Za-z0-9_]+$') { return @{ Ok = $false; Why = 'the name may have only letters, digits and _ (no spaces)' } }
    if ($name -notmatch '^VICTORY_[A-Z0-9_]+$') { return @{ Ok = $false; Why = 'the name must start with VICTORY_' } }
    if ($name -cne $name.ToUpperInvariant()) { $name = $name.ToUpperInvariant(); $notes += 'name put in capitals' }
    if ($value.Length -ge 2 -and (($value.StartsWith('"') -and $value.EndsWith('"')) -or ($value.StartsWith("'") -and $value.EndsWith("'")))) {
        $value = $value.Substring(1, $value.Length - 2); $notes += 'quotes taken off (values go without quotes)'
    }
    return @{ Ok = $true; Name = $name; Value = $value; Notes = $notes }
}

# Pasted text: the good lines, the bad ones with why, and how many were skipped (empty, # comments).
function ConvertFrom-PastedLines([string]$Text) {
    $good = New-Object System.Collections.ArrayList; $bad = New-Object System.Collections.ArrayList; $skipped = 0; $n = 0
    foreach ($raw in ("$Text" -split "`r?`n")) {
        $n++
        $l = $raw.Trim()
        if (-not $l) { continue }
        if ($l.StartsWith('#') -or $l.StartsWith(';') -or $l -match '^rem(\s|$)') { $skipped++; continue }
        $r = ConvertFrom-SettingLine $l
        if ($r.Ok) { [void]$good.Add(@{ Line = $n; Name = $r.Name; Value = $r.Value; Notes = $r.Notes }) }
        else { [void]$bad.Add(@{ Line = $n; Text = $l; Why = $r.Why }) }
    }
    return @{ Good = $good; Bad = $bad; Skipped = $skipped }
}

# Back to the defaults: the file copied to victory-settings.backup-<time>.txt first (beside it; git ignores that
# name), then removed. Returns the backup's path ('' when there was no file).
function Reset-SettingsFile([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return '' }
    $backup = Join-Path ([IO.Path]::GetDirectoryName($Path)) ('victory-settings.backup-{0:yyyyMMdd-HHmmss}.txt' -f (Get-Date))
    Copy-Item -LiteralPath $Path -Destination $backup -Force
    if ((Get-FileHash -LiteralPath $backup).Hash -ne (Get-FileHash -LiteralPath $Path).Hash) { throw 'the backup copy does not match: nothing removed' }
    Remove-Item -LiteralPath $Path -Force
    return $backup
}

# Settings files the game never reads: the names Windows' hidden extensions and Notepad make, or the right name in the
# scripts folder.
function Find-StraySettings([string]$Dir) {
    $names = @('victory-settings.txt.txt', 'victory-settings', 'victory-settings.txt.ini', 'victory-settings.ini', 'victory_settings.txt',
        'victory-setting.txt', 'victory settings.txt', 'victory-settings (1).txt', 'victorysettings.txt')
    $found = @()
    foreach ($n in $names) { $p = Join-Path $Dir $n; if (Test-Path -LiteralPath $p -PathType Leaf) { $found += $p } }
    $inScripts = Join-Path (Join-Path $Dir 'scripts') $SettingsName
    if (Test-Path -LiteralPath $inScripts -PathType Leaf) { $found += $inScripts }
    return $found
}

# Their setting lines put over the right file; each stray renamed <name>.merged-<time> so it is not taken twice.
function Merge-StraySettings([string]$Dir, [string[]]$Paths) {
    $target = Join-Path $Dir $SettingsName
    $entries = Read-SettingsFile $target
    $n = 0
    foreach ($p in $Paths) {
        foreach ($e in (Read-SettingsFile $p)) {
            if ($e.Kind -eq 'setting') { [void](Set-SettingEntry $entries $e.Name $e.Value); $n++ }
        }
    }
    Write-SettingsFile $target $entries
    foreach ($p in $Paths) { Rename-Item -LiteralPath $p -NewName ('{0}.merged-{1:yyyyMMdd-HHmmss}' -f [IO.Path]::GetFileName($p), (Get-Date)) }
    return $n
}

# launcher.ini: this window's own choices (mode=N), never read by the game.
function Read-LauncherIni([string]$Dir) {
    $h = @{}
    try {
        $p = Join-Path $Dir $IniName
        if (Test-Path -LiteralPath $p) {
            foreach ($l in [IO.File]::ReadAllLines($p)) { if ($l -match '^\s*([A-Za-z0-9_]+)\s*=(.*)$') { $h[$Matches[1].ToLowerInvariant()] = $Matches[2].Trim() } }
        }
    } catch { }
    return $h
}
function Write-LauncherIni([string]$Dir, [hashtable]$H) {
    $lines = @("# Xiaohu-Launcher.cmd's own choices. The game does not read this file; victory-settings.txt is the game's.")
    foreach ($k in ($H.Keys | Sort-Object)) { $lines += "$k=$($H[$k])" }
    [IO.File]::WriteAllText((Join-Path $Dir $IniName), (($lines -join "`r`n") + "`r`n"), (New-Object Text.UTF8Encoding($false)))
}

# ---- Modes and starting the game --------------------------------------------------------------------------------

# The modes of PLAY_FRAMEGEN.cmd (scripts\play-gta6-framegen.ps1 sets what each means) and PLAY_16GB.cmd.
$Modes = @(
    @{ Id = '1'; Num = '1'; Title = 'Series X 1440p + DLSS Quality + frame gen'; Sub = 'The sharpest picture with frame generation. Slower.'; Tag = 'SHARPER, SLOWER'; Kind = '' }
    @{ Id = '2'; Num = '2'; Title = 'Series X 1440p + DLSS Quality'; Sub = 'As 1, without frame generation.'; Tag = ''; Kind = '' }
    @{ Id = '3'; Num = '3'; Title = 'Series S + DLSS/FSR Quality + frame gen (Recommended)'; Sub = 'Best all-around smoothness and FPS across all PCs.'; Tag = 'RECOMMENDED'; Kind = 'rec' }
    @{ Id = '4'; Num = '4'; Title = 'Series X 1440p + DLSS Performance + frame gen'; Sub = 'Series X with the faster DLSS mode.'; Tag = ''; Kind = '' }
    @{ Id = '5'; Num = '5'; Title = 'EXTREME Series S'; Sub = 'DLSS Performance + frame gen + big pools + High priority.'; Tag = 'EXTREME'; Kind = 'hot' }
    @{ Id = '6'; Num = '6'; Title = 'EXTREME Series X 1440p'; Sub = 'DLSS Performance + frame gen + big pools + High priority.'; Tag = 'EXTREME'; Kind = 'hot' }
    @{ Id = '7'; Num = '7'; Title = 'LOW SPEC (8 GB cards)'; Sub = 'Series S + DLSS Performance + frame gen, less texture memory.'; Tag = 'LOW SPEC 8 GB'; Kind = '' }
    @{ Id = '16'; Num = '16'; Title = '16 GB RAM profile'; Sub = 'Series S + DLSS Quality, no frame gen, lower memory caps (PLAY_16GB.cmd).'; Tag = '16 GB RAM'; Kind = '' }
)
$ModeIds = @($Modes | ForEach-Object { $_.Id })

# What PLAY (or Check setup / Preload Shaders) runs: the .cmd and its cmd.exe arguments (the .cmd's own console window).
function Get-PlayCommand([string]$Mode, [switch]$Check, [switch]$Preload) {
    $file = if ($Mode -eq '16' -and -not $Preload) { 'PLAY_16GB.cmd' } else { 'PLAY_FRAMEGEN.cmd' }
    $path = Join-Path $repo $file
    $arg = if ($Preload) { if ($Mode -eq '16') { 'preload' } else { "preload $Mode" } } elseif ($Check) { 'check' } elseif ($Mode -eq '16') { '' } else { $Mode }
    $inner = if ($arg) { "`"$path`" $arg" } else { "`"$path`"" }
    return @{ File = $file; Path = $path; Arguments = "/c `"$inner`"" }
}

# PowerShell for the report: pwsh where there is one, as REPORT.cmd chooses (`where pwsh`).
function Get-ReportShell {
    $c = Get-Command pwsh -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { return $c.Source }
    return 'powershell'
}

# ---- Background work (the window never waits) ------------------------------------------------------------------

# This PC, as the launch scripts read it. Runs in its own runspace; returns a hashtable.
$ReadPc = {
    param([string]$Scripts, [string]$Repo, [string]$SettingsFile)
    $ErrorActionPreference = 'Continue'
    $o = @{ Checks = $false; GpuName = ''; CardMB = [int64]0; Card8BelowMB = 10000; NoDlss = $false; RamMB = [int64]0; CommitMB = [int64]0
        Hags = ''; Avx2 = ''; GameDir = ''; GameFrom = ''; GameTxtBad = ''; TomlGame = ''; Dlss = $false; Fsr = $false; Built = ''
        Version = ''; CheckLines = @(); Errors = @() }
    try { . (Join-Path $Scripts 'launch-checks.ps1'); $o.Checks = [bool](Get-Command Format-LaunchChecks -ErrorAction SilentlyContinue) }
    catch { $o.Errors += "launch-checks.ps1: $($_.Exception.Message)" }
    if ($o.Checks) { $o.Card8BelowMB = $card8BelowMB }
    # The card the game takes: VICTORY_ADAPTER in victory-settings.txt, else this window's (play-gta6-framegen.ps1).
    $adapter = $env:VICTORY_ADAPTER; $cacheNamed = $env:VICTORY_CACHE_DIR; $slNamed = $env:VICTORY_STREAMLINE_DIR
    try {
        if (Test-Path -LiteralPath $SettingsFile) {
            foreach ($line in Get-Content -LiteralPath $SettingsFile -ErrorAction SilentlyContinue) {
                if ($line -match '^\s*VICTORY_ADAPTER\s*=(.+)$') { $adapter = $Matches[1].Trim() }
                if ($line -match '^\s*VICTORY_CACHE_DIR\s*=(.+)$') { $cacheNamed = $Matches[1].Trim() }
                if ($line -match '^\s*VICTORY_STREAMLINE_DIR\s*=(.*)$') { $v = $Matches[1].Trim(); $slNamed = if ($v) { $v } else { $env:VICTORY_STREAMLINE_DIR } }
            }
        }
    } catch { }
    if ($o.Checks) {
        try {
            $sel = if (Get-Command Get-SelectedCard -ErrorAction SilentlyContinue) { Get-SelectedCard $adapter } else { $null }
            if ($sel) {
                $o.GpuName = [string]$sel.Name
                $o.CardMB = [int64]$sel.DedicatedMB
            } else {
                $o.GpuName = [string](Get-CardOwnMB $adapter -NameOnly)
                $o.CardMB = [int64](Get-CardOwnMB $adapter)
            }
        } catch { }
    }
    if (-not $o.GpuName) {
        try { $o.GpuName = [string](Get-CimInstance Win32_VideoController -OperationTimeoutSec 3 -ErrorAction Stop | Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -First 1).Name } catch { }
    }
    if ($o.Checks -and $o.GpuName) {
        $o.NoDlss = [bool](Test-CardWithoutDlss $o.GpuName)
        $o.VfgAuto = [bool](Test-VfgAutoCard $o.GpuName)
    }

    # The game folder, as play-gta6-framegen.ps1 finds it: game_dir.txt, then near this folder, then two levels of
    # every drive.
    function Test-GameDir([string]$d) {
        try {
            if (-not $d -or -not (Test-Path -LiteralPath (Join-Path $d 'game_scarlett_master.exe'))) { return $false }
            return (Test-Path -LiteralPath (Join-Path $d 'shaders.rpf')) -or (Test-Path -LiteralPath (Join-Path $d 'MicrosoftGame.config'))
        } catch { return $false }
    }
    try {
        $txt = Join-Path $Repo 'game_dir.txt'
        if (Test-Path -LiteralPath $txt) {
            $first = Get-Content -LiteralPath $txt -Encoding UTF8 -TotalCount 1
            $d = if ($first) { "$first".Trim().Trim('"') } else { '' }
            if (Test-GameDir $d) { $o.GameDir = $d; $o.GameFrom = 'saved in game_dir.txt' } else { $o.GameTxtBad = $d }
        }
        if (-not $o.GameDir) {
            $up = Split-Path $Repo -Parent
            for ($i = 0; $i -lt 3 -and $up -and -not $o.GameDir; $i++) {
                if (Test-GameDir $up) { $o.GameDir = $up; break }
                foreach ($c in @(Get-ChildItem -LiteralPath $up -Directory -ErrorAction SilentlyContinue)) { if (Test-GameDir $c.FullName) { $o.GameDir = $c.FullName; break } }
                $up = Split-Path $up -Parent
            }
            if ($o.GameDir) { $o.GameFrom = 'found near this folder (each start finds it again)' }
        }
        if (-not $o.GameDir) {
            foreach ($drive in (Get-PSDrive -PSProvider FileSystem | Where-Object { $null -ne $_.Free })) {
                $cands = @(Get-ChildItem -LiteralPath $drive.Root -Directory -ErrorAction SilentlyContinue)
                $cands += @($cands | ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Directory -ErrorAction SilentlyContinue })
                foreach ($c in $cands) { if (Test-GameDir $c.FullName) { $o.GameDir = $c.FullName; break } }
                if ($o.GameDir) { $o.GameFrom = "found in $($drive.Root) (each start looks again; Browse saves it)"; break }
            }
        }
        $toml = Join-Path $Repo 'victory.toml'
        if (Test-Path -LiteralPath $toml) {
            foreach ($line in [IO.File]::ReadAllLines($toml)) {
                if ($line -match "^\s*game_dir\s*=\s*['""]([^'""]+)['""]") { if (Test-GameDir $Matches[1]) { $o.TomlGame = $Matches[1] }; break }
            }
        }
    } catch { $o.Errors += "game folder: $($_.Exception.Message)" }

    if ($o.Checks) {
        try {
            $r = Get-LaunchReadings $o.GameDir (Get-CacheDir $cacheNamed $Repo)
            $o.RamMB = [int64]$r.RamMB; $o.CommitMB = [int64]$r.CommitMB; $o.Hags = [string]$r.Hags
            $small = $o.CardMB -gt 0 -and $o.CardMB -lt $card8BelowMB
            $o.CheckLines = @(Format-LaunchChecks $r $true $o.CardMB $small '(the launcher turns it on by itself)')
        } catch { $o.Errors += "readings: $($_.Exception.Message)" }
    }
    if (-not $o.RamMB) { try { $o.RamMB = [int64]((Get-CimInstance Win32_ComputerSystem -OperationTimeoutSec 3 -ErrorAction Stop).TotalPhysicalMemory / 1MB) } catch { } }

    # AVX2: PowerShell 7 answers itself; else scripts\cpu-check.ps1 (exit 3: none), as play-foxhound.ps1 runs it.
    try {
        $t = [Type]::GetType('System.Runtime.Intrinsics.X86.Avx2')
        if ($t -and $t.GetProperty('IsSupported').GetValue($null)) { $o.Avx2 = 'yes' }
        else {
            $exe = [Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
            $psi = New-Object Diagnostics.ProcessStartInfo($exe, "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $Scripts 'cpu-check.ps1')`"")
            $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true; $psi.RedirectStandardOutput = $true
            $p = [Diagnostics.Process]::Start($psi)
            $null = $p.StandardOutput.ReadToEnd()
            if ($p.WaitForExit(20000)) { $o.Avx2 = if ($p.ExitCode -eq 3) { 'no' } else { 'ok' } }
        }
    } catch { }

    $sl = if ($slNamed) { $slNamed } else { Join-Path $Repo 'nvidia-sdk\Streamline\bin\x64' }
    $o.Dlss = Test-Path -LiteralPath (Join-Path $sl 'sl.interposer.dll')
    if ($o.Checks) { try { $o.Vfg = [bool](Test-VfgFiles (Get-VfgDir $Repo)) } catch { } }
    if ($o.Checks -and $o.NoDlss) { try { $o.Fsr = [bool](Test-FsrFiles (Get-FsrDir $Repo)) } catch { } }
    $exePath = Join-Path $Repo 'target\release\victory.exe'
    if (Test-Path -LiteralPath $exePath) { $o.Built = (Get-Item -LiteralPath $exePath).LastWriteTime.ToString('d MMM yyyy, HH:mm', [Globalization.CultureInfo]::InvariantCulture) }

    # The version, as scripts\report.ps1 finds it (git describe; HOW-TO-RUN.md's third line; FORK.md), then the zip's
    # folder name (...-v1.9.15), then the newest release in docs\STABLE-V1.md.
    try {
        if ((Test-Path -LiteralPath (Join-Path $Repo '.git')) -and (Get-Command git -ErrorAction SilentlyContinue)) {
            $v = & git -C $Repo describe --tags --always 2>$null
            if ($LASTEXITCODE -eq 0 -and "$v".Trim()) { $o.Version = "$v".Trim() }
        }
    } catch { }
    $verRe = '(?i)stable[ -]v(\d+(?:\.\d+)*)'
    try {
        if (-not $o.Version) {
            $how = Join-Path $Repo 'HOW-TO-RUN.md'
            if (Test-Path -LiteralPath $how) {
                $third = @(Get-Content -LiteralPath $how -TotalCount 3 -Encoding UTF8)
                if ($third.Count -ge 3 -and $third[2] -match $verRe) { $o.Version = "stable v$($Matches[1])" }
            }
        }
        if (-not $o.Version) {
            $fork = Join-Path $Repo 'FORK.md'
            if (Test-Path -LiteralPath $fork) {
                foreach ($line in [IO.File]::ReadAllLines($fork)) { if ($line -match '^#+ What it changes' -and $line -match $verRe) { $o.Version = "stable v$($Matches[1])"; break } }
            }
        }
        if (-not $o.Version -and (Split-Path $Repo -Leaf) -match '(?i)(?:^|[-_ ])(v\d+(?:\.\d+)+)$') { $o.Version = $Matches[1] }
        if (-not $o.Version) {
            $doc = Join-Path $Repo 'docs\STABLE-V1.md'
            if (Test-Path -LiteralPath $doc) {
                $best = $null
                foreach ($m in [regex]::Matches([IO.File]::ReadAllText($doc), '(?m)^#+ (stable-v(\d+(?:\.\d+)*))')) {
                    $ver = [version]($m.Groups[2].Value + $(if ($m.Groups[2].Value -notmatch '\.') { '.0' } else { '' }))
                    if (-not $best -or $ver -gt $best.V) { $best = @{ V = $ver; Name = $m.Groups[1].Value } }
                }
                if ($best) { $o.Version = $best.Name }
            }
        }
    } catch { }
    $o.ShaderStatus = $null
    if ($o.Checks -and (Get-Command Get-ShaderCacheStatus -ErrorAction SilentlyContinue)) {
        try { $o.ShaderStatus = Get-ShaderCacheStatus -Repo $Repo -SettingsFile $SettingsFile -CacheNamed $cacheNamed } catch { }
    }
    return $o
}

# Fast (<50 ms) shader cache status check via scripts\launch-checks.ps1 and `victory.exe shader-key`.
$ReadShaders = {
    param([string]$Scripts, [string]$Repo, [string]$SettingsFile)
    $ErrorActionPreference = 'Continue'
    try {
        . (Join-Path $Scripts 'launch-checks.ps1')
        if (Get-Command Get-ShaderCacheStatus -ErrorAction SilentlyContinue) {
            return Get-ShaderCacheStatus -Repo $Repo -SettingsFile $SettingsFile
        }
    } catch { }
    return $null
}

# scripts\report.ps1 run as REPORT.cmd runs it (VICTORY_REPORT_DETAILS=1 unless set; pwsh where there is one); its
# text returned. $Extra: '-NoSave' for the self-test (no file, no clipboard).
$RunReport = {
    param([string]$Shell, [string]$Ps1, [string]$Extra)
    $psi = New-Object Diagnostics.ProcessStartInfo($Shell, "-NoProfile -ExecutionPolicy Bypass -File `"$Ps1`" $Extra")
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true; $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
    $psi.WorkingDirectory = Split-Path (Split-Path $Ps1 -Parent) -Parent
    if (-not $env:VICTORY_REPORT_DETAILS) { $psi.EnvironmentVariables['VICTORY_REPORT_DETAILS'] = '1' }
    $p = [Diagnostics.Process]::Start($psi)
    $out = $p.StandardOutput.ReadToEndAsync(); $err = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(240000)) { try { $p.Kill() } catch { }; return @{ Out = $out.Result; Err = 'The report took over 4 minutes and was stopped.'; Code = -1 } }
    return @{ Out = $out.Result; Err = $err.Result; Code = $p.ExitCode }
}

$script:Jobs = New-Object System.Collections.ArrayList
function Start-Background([scriptblock]$Work, [object[]]$ArgList, [scriptblock]$Done) {
    $iss = [Management.Automation.Runspaces.InitialSessionState]::CreateDefault()
    try { $iss.ExecutionPolicy = [Microsoft.PowerShell.ExecutionPolicy]::Bypass } catch { }
    $rs = [Management.Automation.Runspaces.RunspaceFactory]::CreateRunspace($iss)
    $rs.Open()
    $ps = [PowerShell]::Create()
    $ps.Runspace = $rs
    [void]$ps.AddScript($Work.ToString())
    foreach ($a in $ArgList) { [void]$ps.AddArgument($a) }
    [void]$script:Jobs.Add(@{ Ps = $ps; Rs = $rs; Handle = $ps.BeginInvoke(); Done = $Done })
    if ($script:JobTimer -and -not $script:JobTimer.IsEnabled) { $script:JobTimer.Start() }
}
# Finished work handed to its Done block, on the window's thread.
function Invoke-JobPump {
    foreach ($j in @($script:Jobs)) {
        if (-not $j.Handle.IsCompleted) { continue }
        $script:Jobs.Remove($j)
        $result = $null; $err = $null
        try {
            $out = $j.Ps.EndInvoke($j.Handle)
            # (A hashtable: PowerShell hands it over unwrapped; .BaseObject on it would be a key lookup.)
            if ($out -and $out.Count) { $result = $out[0] }
        } catch { $err = $_.Exception.Message }
        try { $j.Ps.Dispose(); $j.Rs.Dispose() } catch { }
        try { & $j.Done $result $err } catch { Set-Status "Something went wrong: $($_.Exception.Message)" }
    }
}
function Wait-Background([int]$Seconds) {
    $end = (Get-Date).AddSeconds($Seconds)
    while ($script:Jobs.Count -and (Get-Date) -lt $end) { Start-Sleep -Milliseconds 100; Invoke-JobPump }
    return $script:Jobs.Count -eq 0
}

# ---- The window -------------------------------------------------------------------------------------------------

function ConvertTo-XmlText([string]$s) { [Security.SecurityElement]::Escape($s) }

function New-ModeCardXaml($m) {
    $pill = switch ($m.Kind) { 'rec' { 'PillAccent' } 'hot' { 'PillHot' } default { 'Pill' } }
    $tag = if ($m.Tag) { "<Border Style=`"{StaticResource $pill}`" Margin=`"0,8,8,0`"><TextBlock Text=`"$(ConvertTo-XmlText $m.Tag)`" Style=`"{StaticResource PillText}`"/></Border>" } else { '' }
    $size = if ($m.Num.Length -gt 1) { '15' } else { '18' }
    @"
<RadioButton x:Name="Mode$($m.Id)" Style="{StaticResource ModeCard}" Tag="$($m.Id)" AutomationProperties.Name="$(ConvertTo-XmlText "Mode $($m.Num): $($m.Title). $($m.Sub)")">
  <Grid>
    <Grid.ColumnDefinitions><ColumnDefinition Width="Auto"/><ColumnDefinition Width="*"/></Grid.ColumnDefinitions>
    <Border x:Name="Badge$($m.Id)" Width="40" Height="40" CornerRadius="11" Background="#262A3A" VerticalAlignment="Top">
      <TextBlock x:Name="BadgeText$($m.Id)" Text="$($m.Num)" FontSize="$size" FontWeight="Bold" HorizontalAlignment="Center" VerticalAlignment="Center" Foreground="#E9ECF2"/>
    </Border>
    <StackPanel Grid.Column="1" Margin="14,0,0,0">
      <TextBlock Text="$(ConvertTo-XmlText $m.Title)" FontSize="15" FontWeight="SemiBold" TextWrapping="Wrap"/>
      <TextBlock Text="$(ConvertTo-XmlText $m.Sub)" Foreground="#98A2B3" FontSize="13" TextWrapping="Wrap" Margin="0,3,0,0"/>
      <WrapPanel>
        $tag
        <Border x:Name="ForPc$($m.Id)" Style="{StaticResource PillOk}" Margin="0,8,8,0" Visibility="Collapsed"><TextBlock Text="FOR THIS PC" Style="{StaticResource PillText}"/></Border>
      </WrapPanel>
    </StackPanel>
  </Grid>
</RadioButton>
"@
}

$SysRows = @(
    @{ Id = 'Gpu'; Label = 'GRAPHICS CARD' }
    @{ Id = 'Ram'; Label = 'MEMORY (RAM)' }
    @{ Id = 'Hags'; Label = 'GPU SCHEDULING (HAGS)' }
    @{ Id = 'Cpu'; Label = 'PROCESSOR (AVX2)' }
    @{ Id = 'Game'; Label = 'GAME FOLDER' }
    @{ Id = 'Dlss'; Label = 'DLSS FILES' }
    @{ Id = 'Built'; Label = 'XIAOHU ENGINE (victory.exe)' }
)
function New-SysRowXaml($r) {
    $extra = ''
    if ($r.Id -eq 'Game') {
        $extra = '<WrapPanel Margin="0,8,0,0"><Button x:Name="GameBrowse" Content="Browse..." Padding="12,5" ToolTip="Pick game_scarlett_master.exe in your game folder; saved in game_dir.txt"/><Button x:Name="GameOpen" Style="{StaticResource GhostBtn}" Content="Open folder" Padding="10,5" Margin="6,0,0,0" IsEnabled="False"/></WrapPanel>'
    } elseif ($r.Id -eq 'Dlss') {
        $extra = '<WrapPanel x:Name="VfgActions" Margin="0,8,0,0" Visibility="Collapsed"><Button x:Name="VfgGet" Content="Get NVIDIA VFG" Padding="12,5" ToolTip="Run Get-NVIDIA-VFG.cmd to fetch optional NVIDIA VFG files (about 210 MB, once; Ada/Blackwell only)"/></WrapPanel>'
    }
    @"
<Grid Margin="0,0,0,14">
  <Grid.ColumnDefinitions><ColumnDefinition Width="20"/><ColumnDefinition Width="*"/></Grid.ColumnDefinitions>
  <Ellipse x:Name="Dot$($r.Id)" Width="10" Height="10" Fill="#4A5266" VerticalAlignment="Top" HorizontalAlignment="Left" Margin="0,5,0,0"/>
  <StackPanel Grid.Column="1">
    <TextBlock Text="$(ConvertTo-XmlText $r.Label)" Style="{StaticResource Caps}"/>
    <TextBlock x:Name="Val$($r.Id)" Text="reading..." TextWrapping="Wrap" FontWeight="SemiBold" Margin="0,2,0,0"/>
    <TextBlock x:Name="Sub$($r.Id)" Style="{StaticResource Muted}" TextWrapping="Wrap" FontSize="12.5" Visibility="Collapsed" Margin="0,2,0,0"/>
    $extra
  </StackPanel>
</Grid>
"@
}

$Presets = @(
    @{ Id = 'PresetRam16'; Text = '16 GB RAM profile'; Line = 'VICTORY_RAM16_PROFILE=1'; Tip = 'Series S, frame generation off, lower memory caps, with every mode' }
    @{ Id = 'PresetSmallRam'; Text = 'Small-RAM windows'; Line = 'VICTORY_SMALL_RAM_WINDOWS=1'; Tip = 'Smaller memory windows on PCs with 16 GB of RAM or less' }
    @{ Id = 'PresetWater'; Text = 'Darker water (faster)'; Line = 'VICTORY_WATER_LIGHT=0'; Tip = 'Darker water, faster on PCs held back by the card' }
)
$presetXaml = ($Presets | ForEach-Object { "<Button x:Name=`"$($_.Id)`" Content=`"$(ConvertTo-XmlText $_.Text)`" ToolTip=`"$(ConvertTo-XmlText "$($_.Line): $($_.Tip)")`" Margin=`"0,0,8,8`"/>" }) -join "`r`n"

$Xaml = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="Xiaohu Launcher" Width="1200" Height="800" MinWidth="720" MinHeight="460"
        WindowStartupLocation="CenterScreen" Background="#0B0E14" Foreground="#E9ECF2"
        FontFamily="Segoe UI" FontSize="14" UseLayoutRounding="True" SnapsToDevicePixels="True" ResizeMode="CanResize">
  <WindowChrome.WindowChrome>
    <WindowChrome CaptionHeight="46" ResizeBorderThickness="6" CornerRadius="0" GlassFrameThickness="0,0,0,1" UseAeroCaptionButtons="False"/>
  </WindowChrome.WindowChrome>
  <Border x:Name="RootBorder" Background="#0B0E14" BorderBrush="#232A38" BorderThickness="1"
          TextElement.Foreground="#E9ECF2" TextElement.FontFamily="Segoe UI" TextElement.FontSize="14">
    <Border.Resources>
      <!-- Text -->
      <Style x:Key="H1" TargetType="TextBlock"><Setter Property="FontSize" Value="22"/><Setter Property="FontWeight" Value="SemiBold"/><Setter Property="Foreground" Value="#F5F7FA"/></Style>
      <Style x:Key="H2" TargetType="TextBlock"><Setter Property="FontSize" Value="16"/><Setter Property="FontWeight" Value="SemiBold"/><Setter Property="Foreground" Value="#F5F7FA"/></Style>
      <Style x:Key="Muted" TargetType="TextBlock"><Setter Property="Foreground" Value="#98A2B3"/><Setter Property="TextWrapping" Value="Wrap"/></Style>
      <Style x:Key="Caps" TargetType="TextBlock"><Setter Property="FontSize" Value="11.5"/><Setter Property="FontWeight" Value="Bold"/><Setter Property="Foreground" Value="#7D8799"/></Style>
      <Style x:Key="PillText" TargetType="TextBlock"><Setter Property="FontSize" Value="11"/><Setter Property="FontWeight" Value="Bold"/></Style>
      <!-- Surfaces -->
      <Style x:Key="Card" TargetType="Border"><Setter Property="Background" Value="#131720"/><Setter Property="BorderBrush" Value="#222938"/><Setter Property="BorderThickness" Value="1"/><Setter Property="CornerRadius" Value="14"/><Setter Property="Padding" Value="18"/></Style>
      <Style x:Key="AccentCard" TargetType="Border" BasedOn="{StaticResource Card}"><Setter Property="Background" Value="#1B160D"/><Setter Property="BorderBrush" Value="#5C4114"/></Style>
      <Style x:Key="WarnCard" TargetType="Border" BasedOn="{StaticResource Card}"><Setter Property="Background" Value="#241E14"/><Setter Property="BorderBrush" Value="#5A4520"/><Setter Property="Padding" Value="14,10"/></Style>
      <Style x:Key="Pill" TargetType="Border"><Setter Property="CornerRadius" Value="6"/><Setter Property="Padding" Value="7,2"/><Setter Property="Background" Value="#222836"/><Setter Property="TextElement.Foreground" Value="#B9C0CE"/></Style>
      <Style x:Key="PillAccent" TargetType="Border" BasedOn="{StaticResource Pill}"><Setter Property="Background" Value="#33250C"/><Setter Property="TextElement.Foreground" Value="#FCD34D"/></Style>
      <Style x:Key="PillHot" TargetType="Border" BasedOn="{StaticResource Pill}"><Setter Property="Background" Value="#3B1E18"/><Setter Property="TextElement.Foreground" Value="#FDA481"/></Style>
      <Style x:Key="PillOk" TargetType="Border" BasedOn="{StaticResource Pill}"><Setter Property="Background" Value="#123326"/><Setter Property="TextElement.Foreground" Value="#6EE7B7"/></Style>
      <Style x:Key="PillWarn" TargetType="Border" BasedOn="{StaticResource Pill}"><Setter Property="Background" Value="#3A2B12"/><Setter Property="TextElement.Foreground" Value="#F5C96B"/></Style>
      <!-- Scroll bars and viewers -->
      <Style x:Key="ScrollThumb" TargetType="Thumb">
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Thumb">
          <Border x:Name="T" CornerRadius="4" Background="#32394A" Margin="2"/>
          <ControlTemplate.Triggers><Trigger Property="IsMouseOver" Value="True"><Setter TargetName="T" Property="Background" Value="#49536B"/></Trigger>
            <Trigger Property="IsDragging" Value="True"><Setter TargetName="T" Property="Background" Value="#F59E0B"/></Trigger></ControlTemplate.Triggers>
        </ControlTemplate></Setter.Value></Setter>
      </Style>
      <Style TargetType="ScrollBar">
        <Setter Property="Width" Value="12"/><Setter Property="MinWidth" Value="12"/><Setter Property="Background" Value="Transparent"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="ScrollBar">
          <Track x:Name="PART_Track" Orientation="Vertical" IsDirectionReversed="True"><Track.Thumb><Thumb Style="{StaticResource ScrollThumb}"/></Track.Thumb></Track>
        </ControlTemplate></Setter.Value></Setter>
        <Style.Triggers><Trigger Property="Orientation" Value="Horizontal">
          <Setter Property="Width" Value="Auto"/><Setter Property="MinWidth" Value="0"/><Setter Property="Height" Value="12"/><Setter Property="MinHeight" Value="12"/>
          <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="ScrollBar">
            <Track x:Name="PART_Track" Orientation="Horizontal" IsDirectionReversed="False"><Track.Thumb><Thumb Style="{StaticResource ScrollThumb}"/></Track.Thumb></Track>
          </ControlTemplate></Setter.Value></Setter>
        </Trigger></Style.Triggers>
      </Style>
      <Style TargetType="ScrollViewer">
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="ScrollViewer">
          <Grid>
            <Grid.ColumnDefinitions><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
            <Grid.RowDefinitions><RowDefinition Height="*"/><RowDefinition Height="Auto"/></Grid.RowDefinitions>
            <ScrollContentPresenter x:Name="PART_ScrollContentPresenter" Margin="{TemplateBinding Padding}" CanContentScroll="{TemplateBinding CanContentScroll}"/>
            <ScrollBar x:Name="PART_VerticalScrollBar" Grid.Column="1" Value="{TemplateBinding VerticalOffset}" Maximum="{TemplateBinding ScrollableHeight}" ViewportSize="{TemplateBinding ViewportHeight}" Visibility="{TemplateBinding ComputedVerticalScrollBarVisibility}"/>
            <ScrollBar x:Name="PART_HorizontalScrollBar" Grid.Row="1" Orientation="Horizontal" Value="{TemplateBinding HorizontalOffset}" Maximum="{TemplateBinding ScrollableWidth}" ViewportSize="{TemplateBinding ViewportWidth}" Visibility="{TemplateBinding ComputedHorizontalScrollBarVisibility}"/>
          </Grid>
        </ControlTemplate></Setter.Value></Setter>
      </Style>
      <!-- Buttons -->
      <Style x:Key="Btn" TargetType="Button">
        <Setter Property="Background" Value="#1E2432"/><Setter Property="BorderBrush" Value="#2E3648"/><Setter Property="BorderThickness" Value="1"/>
        <Setter Property="Foreground" Value="#E9ECF2"/><Setter Property="Padding" Value="14,7"/><Setter Property="Cursor" Value="Hand"/>
        <Setter Property="FocusVisualStyle" Value="{x:Null}"/><Setter Property="HorizontalContentAlignment" Value="Center"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Button">
          <Border x:Name="Ring" CornerRadius="11" BorderThickness="2" BorderBrush="Transparent">
            <Border x:Name="Bd" CornerRadius="9" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="{TemplateBinding BorderThickness}" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="{TemplateBinding HorizontalContentAlignment}" VerticalAlignment="Center" RecognizesAccessKey="True"/>
            </Border>
          </Border>
          <ControlTemplate.Triggers>
            <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Ring" Property="BorderBrush" Value="#FBBF24"/></Trigger>
            <Trigger Property="IsEnabled" Value="False"><Setter Property="Opacity" Value="0.45"/></Trigger>
          </ControlTemplate.Triggers>
        </ControlTemplate></Setter.Value></Setter>
        <Style.Triggers>
          <Trigger Property="IsMouseOver" Value="True"><Setter Property="Background" Value="#272F42"/><Setter Property="BorderBrush" Value="#46516B"/></Trigger>
          <Trigger Property="IsPressed" Value="True"><Setter Property="Background" Value="#181D29"/></Trigger>
        </Style.Triggers>
      </Style>
      <Style TargetType="Button" BasedOn="{StaticResource Btn}"/>
      <Style x:Key="AccentBtn" TargetType="Button" BasedOn="{StaticResource Btn}">
        <Setter Property="Background" Value="#F59E0B"/><Setter Property="BorderBrush" Value="#F59E0B"/><Setter Property="Foreground" Value="#0B0E14"/><Setter Property="FontWeight" Value="SemiBold"/>
        <Style.Triggers>
          <Trigger Property="IsMouseOver" Value="True"><Setter Property="Background" Value="#FBBF24"/><Setter Property="BorderBrush" Value="#FBBF24"/></Trigger>
          <Trigger Property="IsPressed" Value="True"><Setter Property="Background" Value="#D97706"/><Setter Property="BorderBrush" Value="#D97706"/></Trigger>
        </Style.Triggers>
      </Style>
      <Style x:Key="DangerBtn" TargetType="Button" BasedOn="{StaticResource Btn}">
        <Setter Property="Background" Value="Transparent"/><Setter Property="BorderBrush" Value="#7A3A44"/><Setter Property="Foreground" Value="#FF9A9A"/>
        <Style.Triggers><Trigger Property="IsMouseOver" Value="True"><Setter Property="Background" Value="#2C1A20"/><Setter Property="BorderBrush" Value="#A04A58"/></Trigger></Style.Triggers>
      </Style>
      <Style x:Key="GhostBtn" TargetType="Button" BasedOn="{StaticResource Btn}">
        <Setter Property="Background" Value="Transparent"/><Setter Property="BorderBrush" Value="Transparent"/><Setter Property="Foreground" Value="#FBBF24"/>
        <Style.Triggers><Trigger Property="IsMouseOver" Value="True"><Setter Property="Background" Value="#261F12"/><Setter Property="BorderBrush" Value="#261F12"/></Trigger></Style.Triggers>
      </Style>
      <Style x:Key="TileBtn" TargetType="Button" BasedOn="{StaticResource Btn}">
        <Setter Property="Background" Value="#131720"/><Setter Property="BorderBrush" Value="#222938"/><Setter Property="Padding" Value="16,14"/>
        <Setter Property="HorizontalContentAlignment" Value="Stretch"/><Setter Property="Width" Value="250"/><Setter Property="Margin" Value="0,0,12,12"/>
        <Style.Triggers><Trigger Property="IsMouseOver" Value="True"><Setter Property="Background" Value="#1A1F2C"/><Setter Property="BorderBrush" Value="#D97706"/></Trigger></Style.Triggers>
      </Style>
      <Style x:Key="ChromeBtn" TargetType="Button">
        <Setter Property="Width" Value="46"/><Setter Property="Height" Value="46"/><Setter Property="Foreground" Value="#B9C0CE"/><Setter Property="Background" Value="Transparent"/>
        <Setter Property="FontFamily" Value="Segoe MDL2 Assets"/><Setter Property="FontSize" Value="10"/><Setter Property="Focusable" Value="False"/>
        <Setter Property="WindowChrome.IsHitTestVisibleInChrome" Value="True"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Button">
          <Border Background="{TemplateBinding Background}"><ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/></Border>
        </ControlTemplate></Setter.Value></Setter>
        <Style.Triggers><Trigger Property="IsMouseOver" Value="True"><Setter Property="Background" Value="#1B202C"/><Setter Property="Foreground" Value="#FFFFFF"/></Trigger></Style.Triggers>
      </Style>
      <Style x:Key="ChromeCloseBtn" TargetType="Button" BasedOn="{StaticResource ChromeBtn}">
        <Style.Triggers><Trigger Property="IsMouseOver" Value="True"><Setter Property="Background" Value="#C42B1C"/><Setter Property="Foreground" Value="#FFFFFF"/></Trigger></Style.Triggers>
      </Style>
      <Style x:Key="NavLink" TargetType="Button">
        <Setter Property="Foreground" Value="#98A2B3"/><Setter Property="Cursor" Value="Hand"/><Setter Property="FocusVisualStyle" Value="{x:Null}"/><Setter Property="Margin" Value="0,1"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Button">
          <Border x:Name="Bd" CornerRadius="9" Background="Transparent" Padding="12,8" BorderThickness="1.5" BorderBrush="Transparent">
            <Grid><Grid.ColumnDefinitions><ColumnDefinition Width="28"/><ColumnDefinition Width="*"/></Grid.ColumnDefinitions>
              <TextBlock Text="{Binding Tag, RelativeSource={RelativeSource TemplatedParent}}" FontFamily="Segoe MDL2 Assets" FontSize="14" VerticalAlignment="Center"/>
              <ContentPresenter Grid.Column="1" VerticalAlignment="Center" RecognizesAccessKey="True"/></Grid>
          </Border>
          <ControlTemplate.Triggers>
            <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="Background" Value="#151923"/><Setter Property="Foreground" Value="#E9ECF2"/></Trigger>
            <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#FBBF24"/></Trigger>
          </ControlTemplate.Triggers>
        </ControlTemplate></Setter.Value></Setter>
      </Style>
      <Style x:Key="Nav" TargetType="RadioButton">
        <Setter Property="Foreground" Value="#B9C0CE"/><Setter Property="FontSize" Value="15"/><Setter Property="Margin" Value="0,2"/>
        <Setter Property="Cursor" Value="Hand"/><Setter Property="FocusVisualStyle" Value="{x:Null}"/><Setter Property="GroupName" Value="Nav"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="RadioButton">
          <Border x:Name="Bd" CornerRadius="10" Background="Transparent" Padding="12,10" BorderThickness="1.5" BorderBrush="Transparent">
            <Grid><Grid.ColumnDefinitions><ColumnDefinition Width="30"/><ColumnDefinition Width="*"/></Grid.ColumnDefinitions>
              <Border x:Name="Bar" Width="3" CornerRadius="2" Background="#F59E0B" HorizontalAlignment="Left" Margin="-13,1,0,1" Visibility="Hidden"/>
              <TextBlock Text="{Binding Tag, RelativeSource={RelativeSource TemplatedParent}}" FontFamily="Segoe MDL2 Assets" FontSize="16" VerticalAlignment="Center"/>
              <ContentPresenter Grid.Column="1" VerticalAlignment="Center" RecognizesAccessKey="True"/></Grid>
          </Border>
          <ControlTemplate.Triggers>
            <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="Background" Value="#151923"/><Setter Property="Foreground" Value="#E9ECF2"/></Trigger>
            <Trigger Property="IsChecked" Value="True"><Setter TargetName="Bd" Property="Background" Value="#1E1910"/><Setter Property="Foreground" Value="#FFFFFF"/><Setter TargetName="Bar" Property="Visibility" Value="Visible"/></Trigger>
            <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#FBBF24"/></Trigger>
          </ControlTemplate.Triggers>
        </ControlTemplate></Setter.Value></Setter>
      </Style>
      <Style x:Key="ModeCard" TargetType="RadioButton">
        <Setter Property="GroupName" Value="Mode"/><Setter Property="Margin" Value="0,0,12,12"/><Setter Property="Cursor" Value="Hand"/>
        <Setter Property="Foreground" Value="#E9ECF2"/><Setter Property="FocusVisualStyle" Value="{x:Null}"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="RadioButton">
          <Border x:Name="Ring" CornerRadius="16" BorderThickness="2" BorderBrush="Transparent">
            <Border x:Name="Bd" CornerRadius="14" Background="#131720" BorderBrush="#222938" BorderThickness="1.5" Padding="16,14">
              <ContentPresenter/>
            </Border>
          </Border>
          <ControlTemplate.Triggers>
            <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="Background" Value="#191F2C"/><Setter TargetName="Bd" Property="BorderBrush" Value="#3C465E"/></Trigger>
            <Trigger Property="IsChecked" Value="True"><Setter TargetName="Bd" Property="Background" Value="#1D1810"/><Setter TargetName="Bd" Property="BorderBrush" Value="#F59E0B"/></Trigger>
            <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Ring" Property="BorderBrush" Value="#FBBF24"/></Trigger>
          </ControlTemplate.Triggers>
        </ControlTemplate></Setter.Value></Setter>
      </Style>
      <Style x:Key="PlayBtn" TargetType="Button">
        <Setter Property="Foreground" Value="#0B0E14"/><Setter Property="Cursor" Value="Hand"/><Setter Property="MinWidth" Value="210"/><Setter Property="Height" Value="66"/>
        <Setter Property="FocusVisualStyle" Value="{x:Null}"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Button">
          <Border x:Name="Ring" CornerRadius="18" BorderThickness="2" BorderBrush="Transparent" Padding="2">
            <Border x:Name="Bd" CornerRadius="15" Padding="30,0">
              <Border.Background><LinearGradientBrush StartPoint="0,0" EndPoint="1,1"><GradientStop Color="#FBBF24" Offset="0"/><GradientStop Color="#F59E0B" Offset="0.55"/><GradientStop Color="#D97706" Offset="1"/></LinearGradientBrush></Border.Background>
              <Border.Effect><DropShadowEffect Color="#F59E0B" BlurRadius="24" ShadowDepth="0" Opacity="0.45"/></Border.Effect>
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
          </Border>
          <ControlTemplate.Triggers>
            <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="Background" Value="#FCD34D"/>
              <Setter TargetName="Bd" Property="Effect"><Setter.Value><DropShadowEffect Color="#FBBF24" BlurRadius="32" ShadowDepth="0" Opacity="0.75"/></Setter.Value></Setter></Trigger>
            <Trigger Property="IsPressed" Value="True"><Setter TargetName="Bd" Property="Background" Value="#D97706"/></Trigger>
            <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Ring" Property="BorderBrush" Value="#FDE68A"/></Trigger>
            <Trigger Property="IsEnabled" Value="False"><Setter TargetName="Bd" Property="Background" Value="#252B38"/><Setter TargetName="Bd" Property="Effect" Value="{x:Null}"/><Setter Property="Foreground" Value="#7D8799"/></Trigger>
          </ControlTemplate.Triggers>
        </ControlTemplate></Setter.Value></Setter>
      </Style>
      <!-- Inputs and lists -->
      <Style TargetType="TextBox">
        <Setter Property="Background" Value="#0E121A"/><Setter Property="Foreground" Value="#E9ECF2"/><Setter Property="BorderBrush" Value="#273042"/><Setter Property="BorderThickness" Value="1"/>
        <Setter Property="CaretBrush" Value="#FBBF24"/><Setter Property="SelectionBrush" Value="#D97706"/><Setter Property="Padding" Value="8,6"/><Setter Property="FocusVisualStyle" Value="{x:Null}"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="TextBox">
          <Border x:Name="Bd" CornerRadius="8" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="{TemplateBinding BorderThickness}">
            <ScrollViewer x:Name="PART_ContentHost" Padding="{TemplateBinding Padding}" Focusable="False"/>
          </Border>
          <ControlTemplate.Triggers>
            <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#3C465E"/></Trigger>
            <Trigger Property="IsReadOnly" Value="True"><Setter TargetName="Bd" Property="Background" Value="#10141D"/></Trigger>
            <Trigger Property="IsKeyboardFocusWithin" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#F59E0B"/></Trigger>
          </ControlTemplate.Triggers>
        </ControlTemplate></Setter.Value></Setter>
      </Style>
      <Style TargetType="ListBoxItem">
        <Setter Property="Foreground" Value="#E9ECF2"/><Setter Property="FocusVisualStyle" Value="{x:Null}"/><Setter Property="HorizontalContentAlignment" Value="Stretch"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="ListBoxItem">
          <Border x:Name="Bd" CornerRadius="8" Padding="10,7" Margin="0,1,4,1" Background="Transparent" BorderThickness="1.5" BorderBrush="Transparent"><ContentPresenter/></Border>
          <ControlTemplate.Triggers>
            <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="Background" Value="#191F2C"/></Trigger>
            <Trigger Property="IsSelected" Value="True"><Setter TargetName="Bd" Property="Background" Value="#261F12"/></Trigger>
            <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#F59E0B"/></Trigger>
          </ControlTemplate.Triggers>
        </ControlTemplate></Setter.Value></Setter>
      </Style>
      <Style TargetType="ToolTip"><Setter Property="Background" Value="#191F2C"/><Setter Property="Foreground" Value="#E9ECF2"/><Setter Property="BorderBrush" Value="#364056"/><Setter Property="Padding" Value="8,5"/></Style>
    </Border.Resources>

    <Grid>
      <Grid.RowDefinitions><RowDefinition Height="46"/><RowDefinition Height="*"/><RowDefinition Height="Auto"/></Grid.RowDefinitions>

      <!-- Title bar -->
      <Grid Grid.Row="0" Background="#080A0F">
        <Grid.ColumnDefinitions><ColumnDefinition Width="Auto"/><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
        <Border Grid.ColumnSpan="3" Height="2" VerticalAlignment="Top" Background="#F59E0B"/>
        <StackPanel Orientation="Horizontal" Margin="18,0,0,0" VerticalAlignment="Center">
          <Viewbox Width="24" Height="24">
            <Canvas Width="24" Height="24">
              <Path Data="M2,3 L8.2,3 L12,9.2 L15.8,3 L22,3 L15.2,12 L22,21 L15.8,21 L12,14.8 L8.2,21 L2,21 L8.8,12 Z" Fill="#F59E0B"/>
              <Path Data="M10.2,3 L13.8,3 L12,6.4 Z" Fill="#FDE68A"/>
              <Path Data="M10.2,21 L13.8,21 L12,17.6 Z" Fill="#D97706"/>
            </Canvas>
          </Viewbox>
          <TextBlock Text="Xiaohu" FontWeight="Bold" FontSize="15.5" Foreground="#F8FAFC" Margin="10,0,0,0" VerticalAlignment="Center"/>
          <TextBlock Text=" Launcher" FontWeight="SemiBold" FontSize="15.5" Foreground="#98A2B3" VerticalAlignment="Center"/>
          <Border Background="#1D1810" BorderBrush="#4A3716" BorderThickness="1" CornerRadius="9" Padding="9,2" Margin="12,0,0,0" VerticalAlignment="Center">
            <TextBlock x:Name="VersionText" Text="reading version..." FontSize="12" Foreground="#FCD34D"/>
          </Border>
        </StackPanel>
        <StackPanel Grid.Column="2" Orientation="Horizontal">
          <Button x:Name="MinBtn" Style="{StaticResource ChromeBtn}" Content="&#xE921;" ToolTip="Minimize"/>
          <Button x:Name="MaxBtn" Style="{StaticResource ChromeBtn}" Content="&#xE922;" ToolTip="Maximize"/>
          <Button x:Name="CloseBtn" Style="{StaticResource ChromeCloseBtn}" Content="&#xE8BB;" ToolTip="Close"/>
        </StackPanel>
      </Grid>

      <!-- Body: navigation and pages -->
      <Grid Grid.Row="1">
        <Grid.ColumnDefinitions><ColumnDefinition Width="210"/><ColumnDefinition Width="*"/></Grid.ColumnDefinitions>
        <DockPanel Grid.Column="0" Background="#080A0F" LastChildFill="False">
          <StackPanel DockPanel.Dock="Top" Margin="12,10,12,0">
            <RadioButton x:Name="NavPlay" Style="{StaticResource Nav}" Tag="&#xE768;" Content="_Play" IsChecked="True" ToolTip="Ctrl+1"/>
            <RadioButton x:Name="NavSettings" Style="{StaticResource Nav}" Tag="&#xE713;" Content="_Settings" ToolTip="Ctrl+2"/>
            <RadioButton x:Name="NavReport" Style="{StaticResource Nav}" Tag="&#xE8A5;" Content="_Report" ToolTip="Ctrl+3"/>
            <RadioButton x:Name="NavHelp" Style="{StaticResource Nav}" Tag="&#xE897;" Content="_Help" ToolTip="Ctrl+4"/>
          </StackPanel>
          <StackPanel DockPanel.Dock="Bottom" Margin="12,0,12,14">
            <TextBlock Text="QUICK LINKS" Style="{StaticResource Caps}" Margin="12,0,0,6"/>
            <Button x:Name="LinkLogs" Style="{StaticResource NavLink}" Tag="&#xE838;" Content="Logs folder"/>
            <Button x:Name="LinkGuide" Style="{StaticResource NavLink}" Tag="&#xE7C3;" Content="How to run"/>
            <Button x:Name="LinkKbm" Style="{StaticResource NavLink}" Tag="&#xE765;" Content="Keyboard and mouse"/>
          </StackPanel>
        </DockPanel>

        <Grid x:Name="Pages" Grid.Column="1">
          <!-- PLAY -->
          <Grid x:Name="PagePlay">
           <Grid.RowDefinitions><RowDefinition Height="*"/><RowDefinition Height="Auto"/></Grid.RowDefinitions>
           <ScrollViewer x:Name="PlayScroll" VerticalScrollBarVisibility="Auto" HorizontalScrollBarVisibility="Disabled" Padding="26,20,26,14" Focusable="False">
            <Grid x:Name="PlayGrid">
              <Grid.ColumnDefinitions><ColumnDefinition x:Name="PlayCol0" Width="330"/><ColumnDefinition x:Name="PlayCol1" Width="*"/></Grid.ColumnDefinitions>
              <Grid.RowDefinitions><RowDefinition Height="Auto"/><RowDefinition Height="Auto"/></Grid.RowDefinitions>
              <StackPanel x:Name="SysColumn" Grid.Column="0" Margin="0,0,24,0">
                <TextBlock Text="This PC" Style="{StaticResource H1}"/>
                <TextBlock Text="Read when the launcher opens. F5 reads it again." Style="{StaticResource Muted}" Margin="0,3,0,14"/>
                <Border Style="{StaticResource Card}" Padding="18,18,18,4">
                  <StackPanel>
@@SYSROWS@@
                  </StackPanel>
                </Border>
                <Border x:Name="RecBox" Style="{StaticResource AccentCard}" Margin="0,14,0,0">
                  <Grid>
                    <Grid.ColumnDefinitions><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
                    <StackPanel>
                      <TextBlock Text="RECOMMENDED FOR THIS PC" Style="{StaticResource Caps}" Foreground="#FBBF24"/>
                      <TextBlock x:Name="RecTitle" Text="Reading this PC..." FontSize="16" FontWeight="SemiBold" TextWrapping="Wrap" Margin="0,4,0,0"/>
                      <TextBlock x:Name="RecWhy" Style="{StaticResource Muted}" FontSize="13" Margin="0,4,0,0"/>
                    </StackPanel>
                    <Button x:Name="RecUse" Grid.Column="1" Style="{StaticResource AccentBtn}" Content="Use it" VerticalAlignment="Center" Margin="12,0,0,0" IsEnabled="False"/>
                  </Grid>
                </Border>
                <ItemsControl x:Name="CheckList" Margin="0,12,0,0">
                  <ItemsControl.ItemTemplate>
                    <DataTemplate>
                      <Border Style="{StaticResource WarnCard}" Margin="0,0,0,8">
                        <Grid><Grid.ColumnDefinitions><ColumnDefinition Width="24"/><ColumnDefinition Width="*"/></Grid.ColumnDefinitions>
                          <TextBlock Text="&#xE7BA;" FontFamily="Segoe MDL2 Assets" Foreground="#F5B94A" Margin="0,2,0,0"/>
                          <TextBlock Grid.Column="1" Text="{Binding}" TextWrapping="Wrap" FontSize="13" Foreground="#F1DDB8"/></Grid>
                      </Border>
                    </DataTemplate>
                  </ItemsControl.ItemTemplate>
                </ItemsControl>
              </StackPanel>

              <StackPanel x:Name="ModeColumn" Grid.Column="1">
                <Border x:Name="ShaderCard" Style="{StaticResource Card}" Margin="0,0,0,16" Padding="18,14">
                  <Grid>
                    <Grid.ColumnDefinitions><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
                    <StackPanel VerticalAlignment="Center" Margin="0,0,14,0">
                      <WrapPanel VerticalAlignment="Center">
                        <Ellipse x:Name="ShaderDot" Width="10" Height="10" Fill="#4A5266" VerticalAlignment="Center" Margin="0,0,8,0"/>
                        <TextBlock Text="SHADER CACHE" Style="{StaticResource Caps}" VerticalAlignment="Center"/>
                        <Border x:Name="ShaderPill" Style="{StaticResource Pill}" Margin="10,0,0,0" VerticalAlignment="Center">
                          <TextBlock x:Name="ShaderPillText" Text="CHECKING" Style="{StaticResource PillText}"/>
                        </Border>
                        <Border x:Name="ShaderHashPill" Style="{StaticResource Pill}" Margin="6,0,0,0" VerticalAlignment="Center" Visibility="Collapsed">
                          <TextBlock x:Name="ShaderHashText" Text="" FontFamily="Consolas" FontSize="11" FontWeight="Bold"/>
                        </Border>
                      </WrapPanel>
                      <TextBlock x:Name="ShaderTitle" Text="Checking shader cache..." FontSize="14.5" FontWeight="SemiBold" TextWrapping="Wrap" Margin="0,6,0,0"/>
                      <TextBlock x:Name="ShaderDetail" Style="{StaticResource Muted}" FontSize="12.5" TextWrapping="Wrap" Margin="0,3,0,0" Visibility="Collapsed"/>
                    </StackPanel>
                    <Button x:Name="PreloadBtn" Grid.Column="1" Content="Preload Shaders" Padding="14,8" VerticalAlignment="Center"
                            AutomationProperties.Name="Preload Shaders"
                            ToolTip="Preload and compile shaders for your current build and victory-settings.txt (PLAY_FRAMEGEN.cmd preload)"/>
                  </Grid>
                </Border>
                <TextBlock Text="Choose a mode" Style="{StaticResource H1}"/>
                <TextBlock Style="{StaticResource Muted}" Margin="0,3,0,14" Text="Mode 3 is recommended for all PCs (best all-around smoothness and FPS). RTX 50 cards get 4x frame generation automatically. Your choice is remembered."/>
                <UniformGrid x:Name="ModeGrid" Columns="2" Margin="0,0,-12,0" KeyboardNavigation.DirectionalNavigation="Contained">
@@MODECARDS@@
                </UniformGrid>
              </StackPanel>
            </Grid>
           </ScrollViewer>
           <!-- The PLAY bar: always in view, below whatever scrolls. -->
           <Border Grid.Row="1" Margin="26,0,26,18" CornerRadius="16" Background="#11151E" BorderBrush="#4A3716" BorderThickness="1" Padding="20,14">
             <Border.Effect><DropShadowEffect Color="#000000" BlurRadius="24" ShadowDepth="0" Opacity="0.5"/></Border.Effect>
             <Grid>
               <Grid.ColumnDefinitions><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
               <StackPanel VerticalAlignment="Center" Margin="0,0,16,0">
                 <TextBlock x:Name="PlaySummary" Text="Mode 3" FontSize="17" FontWeight="SemiBold" TextWrapping="Wrap"/>
                 <TextBlock x:Name="PlayNote" Style="{StaticResource Muted}" FontSize="13" Margin="0,4,0,0" Text="Opens a console window with the game's messages: keep it open while playing. In the game: F1 settings menu, F3 stats panel."/>
               </StackPanel>
               <Button x:Name="CheckBtn" Grid.Column="1" Content="Check setup" Padding="14,8" Margin="0,0,14,0" VerticalAlignment="Center" ToolTip="PLAY_FRAMEGEN.cmd check: paths and what is ready, without starting the game"/>
               <Button x:Name="PlayBtn" Grid.Column="2" Style="{StaticResource PlayBtn}" VerticalAlignment="Center" ToolTip="Ctrl+Enter" AutomationProperties.Name="Play">
                 <StackPanel Orientation="Horizontal">
                   <Path Data="M0,0 L15,9 L0,18 Z" Fill="{Binding Foreground, RelativeSource={RelativeSource AncestorType=Button}}" VerticalAlignment="Center" Margin="0,0,14,0"/>
                   <TextBlock Text="PLAY" FontSize="24" FontWeight="Bold" VerticalAlignment="Center"/>
                 </StackPanel>
               </Button>
             </Grid>
           </Border>
          </Grid>

          <!-- SETTINGS -->
          <ScrollViewer x:Name="PageSettings" Visibility="Collapsed" VerticalScrollBarVisibility="Auto" HorizontalScrollBarVisibility="Disabled" Padding="26,20,26,26" Focusable="False">
            <StackPanel>
              <TextBlock Text="Settings" Style="{StaticResource H1}"/>
              <TextBlock Style="{StaticResource Muted}" Margin="0,3,0,14" Text="victory-settings.txt: switches the game takes at every start, over the mode you choose. The F1 menu in the game saves its choices here too; they are kept. Changes apply at the next start."/>
              <Border Style="{StaticResource Card}" Padding="14,12">
                <Grid>
                  <Grid.ColumnDefinitions><ColumnDefinition Width="Auto"/><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
                  <TextBlock Text="FILE" Style="{StaticResource Caps}" VerticalAlignment="Center" Margin="2,0,12,0"/>
                  <TextBox x:Name="SetPath" Grid.Column="1" IsReadOnly="True" FontFamily="Consolas" FontSize="13" VerticalContentAlignment="Center"/>
                  <Button x:Name="SetOpenFolder" Grid.Column="2" Content="Show in folder" Margin="10,0,0,0"/>
                  <Button x:Name="SetReload" Grid.Column="3" Content="Reload" Margin="8,0,0,0"/>
                </Grid>
              </Border>
              <TextBlock x:Name="SetFileState" Style="{StaticResource Muted}" FontSize="13" Margin="4,8,0,0"/>
              <Border x:Name="SetShaderBox" Style="{StaticResource Card}" Padding="14,10" Margin="0,10,0,0">
                <Grid>
                  <Grid.ColumnDefinitions><ColumnDefinition Width="Auto"/><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
                  <Ellipse x:Name="SetShaderDot" Width="10" Height="10" Fill="#4A5266" VerticalAlignment="Center" Margin="2,0,10,0"/>
                  <TextBlock x:Name="SetShaderText" Grid.Column="1" Text="Checking shader cache status..." TextWrapping="Wrap" FontSize="13" VerticalAlignment="Center" Foreground="#B9C0CE"/>
                  <Button x:Name="SetPreloadBtn" Grid.Column="2" Content="Preload Shaders" Padding="12,6" Margin="12,0,0,0" VerticalAlignment="Center"
                          AutomationProperties.Name="Preload Shaders"
                          ToolTip="Preload shaders for the current victory-settings.txt"/>
                </Grid>
              </Border>
              <Border x:Name="StrayBox" Style="{StaticResource WarnCard}" Visibility="Collapsed" Margin="0,10,0,0">
                <Grid>
                  <Grid.ColumnDefinitions><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
                  <TextBlock x:Name="StrayText" TextWrapping="Wrap" Foreground="#F1DDB8" FontSize="13" VerticalAlignment="Center"/>
                  <Button x:Name="StrayMerge" Grid.Column="1" Content="Move its lines in" Margin="12,0,0,0" VerticalAlignment="Center"/>
                </Grid>
              </Border>
              <Grid x:Name="SetGrid" Margin="0,14,0,0">
                <Grid.ColumnDefinitions><ColumnDefinition x:Name="SetCol0" Width="*"/><ColumnDefinition x:Name="SetCol1" Width="380"/></Grid.ColumnDefinitions>
                <Grid.RowDefinitions><RowDefinition Height="Auto"/><RowDefinition Height="Auto"/></Grid.RowDefinitions>
                <Border x:Name="SetLeft" Style="{StaticResource Card}" Margin="0,0,16,0" VerticalAlignment="Top">
                  <DockPanel>
                    <TextBlock DockPanel.Dock="Top" Text="Lines in the file" Style="{StaticResource H2}"/>
                    <TextBlock DockPanel.Dock="Top" x:Name="SetCount" Style="{StaticResource Muted}" FontSize="13" Margin="0,3,0,10"/>
                    <TextBlock DockPanel.Dock="Bottom" Style="{StaticResource Muted}" FontSize="12.5" Margin="0,10,0,0" Text="Select a line to change or remove it. NAME= with nothing after it puts that switch back to its default."/>
                    <Grid>
                    <TextBlock x:Name="SetEmpty" Text="No lines yet: the game uses its defaults." Style="{StaticResource Muted}" Margin="10,8,0,0" Visibility="Collapsed"/>
                    <ListBox x:Name="SetList" MinHeight="280" MaxHeight="560" Background="Transparent" BorderThickness="0" ScrollViewer.HorizontalScrollBarVisibility="Disabled">
                      <ListBox.ItemTemplate>
                        <DataTemplate>
                          <Grid>
                            <Grid.ColumnDefinitions><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
                            <StackPanel>
                              <TextBlock FontFamily="Consolas" FontSize="13.5" TextWrapping="Wrap"><Run Text="{Binding Name, Mode=OneWay}" Foreground="#E9ECF2"/><Run Text=" = " Foreground="#6B7385"/><Run Text="{Binding Shown, Mode=OneWay}" Foreground="#FCD34D"/></TextBlock>
                              <TextBlock Text="{Binding Note, Mode=OneWay}" FontSize="12" Foreground="#E0B060" TextWrapping="Wrap">
                                <TextBlock.Style><Style TargetType="TextBlock"><Style.Triggers><DataTrigger Binding="{Binding Note}" Value=""><Setter Property="Visibility" Value="Collapsed"/></DataTrigger></Style.Triggers></Style></TextBlock.Style>
                              </TextBlock>
                            </StackPanel>
                            <Border Grid.Column="1" CornerRadius="6" Background="#232838" Padding="7,1" VerticalAlignment="Top" Margin="10,1,0,0"><TextBlock Text="{Binding Kind, Mode=OneWay}" FontSize="11" FontWeight="Bold" Foreground="#B9C0CE"/></Border>
                          </Grid>
                        </DataTemplate>
                      </ListBox.ItemTemplate>
                    </ListBox>
                    </Grid>
                  </DockPanel>
                </Border>
                <StackPanel x:Name="SetRight" Grid.Column="1">
                  <Border Style="{StaticResource Card}">
                    <StackPanel>
                      <TextBlock Text="Add or change a line" Style="{StaticResource H2}"/>
                      <TextBlock Text="NAME" Style="{StaticResource Caps}" Margin="0,12,0,4"/>
                      <TextBox x:Name="SetName" FontFamily="Consolas" FontSize="13.5" CharacterCasing="Upper" AutomationProperties.Name="Setting name"/>
                      <TextBlock Text="VALUE (EMPTY: BACK TO THE DEFAULT)" Style="{StaticResource Caps}" Margin="0,10,0,4"/>
                      <TextBox x:Name="SetValue" FontFamily="Consolas" FontSize="13.5" AutomationProperties.Name="Setting value"/>
                      <WrapPanel Margin="0,12,0,0">
                        <Button x:Name="SetAdd" Style="{StaticResource AccentBtn}" Content="Add / change" Margin="0,0,8,6"/>
                        <Button x:Name="SetRemove" Content="Remove selected" Margin="0,0,8,6" IsEnabled="False"/>
                        <Button x:Name="SetClear" Style="{StaticResource GhostBtn}" Content="Clear" Margin="0,0,0,6"/>
                      </WrapPanel>
                    </StackPanel>
                  </Border>
                  <Border Style="{StaticResource Card}" Margin="0,14,0,0">
                    <StackPanel>
                      <TextBlock Text="Paste lines" Style="{StaticResource H2}"/>
                      <TextBlock Style="{StaticResource Muted}" FontSize="13" Margin="0,4,0,8" Text="One NAME=value a line, as you were sent them, e.g. VICTORY_WATER_LIGHT=0. Lines starting with # are skipped. NAME= with no value: back to the default."/>
                      <TextBox x:Name="PasteBox" AcceptsReturn="True" TextWrapping="NoWrap" MinHeight="100" MaxHeight="220" VerticalScrollBarVisibility="Auto" HorizontalScrollBarVisibility="Auto" FontFamily="Consolas" FontSize="13" AutomationProperties.Name="Lines to paste"/>
                      <WrapPanel Margin="0,10,0,0">
                        <Button x:Name="PasteCheck" Content="Check" Margin="0,0,8,6"/>
                        <Button x:Name="PasteAdd" Style="{StaticResource AccentBtn}" Content="Add these lines" Margin="0,0,0,6"/>
                      </WrapPanel>
                      <TextBlock x:Name="PasteResult" TextWrapping="Wrap" FontSize="13" Foreground="#B9C0CE"/>
                    </StackPanel>
                  </Border>
                  <Border Style="{StaticResource Card}" Margin="0,14,0,0">
                    <StackPanel>
                      <TextBlock Text="Tester presets" Style="{StaticResource H2}"/>
                      <TextBlock Style="{StaticResource Muted}" FontSize="13" Margin="0,4,0,10" Text="None is on. A click adds its line to the file; remove it again in the list."/>
                      <WrapPanel x:Name="PresetPanel">
@@PRESETS@@
                      </WrapPanel>
                    </StackPanel>
                  </Border>
                  <Border Style="{StaticResource Card}" Margin="0,14,0,0">
                    <StackPanel>
                      <TextBlock Text="Reset to defaults" Style="{StaticResource H2}"/>
                      <TextBlock Style="{StaticResource Muted}" FontSize="13" Margin="0,4,0,10" Text="The file is copied to victory-settings.backup-(date).txt beside it first, then removed: every line goes, the F1 menu's too."/>
                      <Button x:Name="SetReset" Style="{StaticResource DangerBtn}" Content="Reset to defaults" HorizontalAlignment="Left"/>
                    </StackPanel>
                  </Border>
                </StackPanel>
              </Grid>
              <TextBlock x:Name="SetStatus" TextWrapping="Wrap" FontSize="13" Foreground="#FBBF24" Margin="4,12,0,0"/>
            </StackPanel>
          </ScrollViewer>

          <!-- REPORT -->
          <Grid x:Name="PageReport" Visibility="Collapsed" Margin="26,20,26,26">
            <Grid.RowDefinitions><RowDefinition Height="Auto"/><RowDefinition Height="Auto"/><RowDefinition Height="Auto"/><RowDefinition Height="*"/></Grid.RowDefinitions>
            <TextBlock Text="Report" Style="{StaticResource H1}"/>
            <TextBlock Grid.Row="1" Style="{StaticResource Muted}" Margin="0,3,0,0" Text="A short report of the last run and this PC for whoever helps you: the same as REPORT.cmd. No user name, computer name or folder paths are in it. It is also saved as victory-report.txt and put on the clipboard."/>
            <WrapPanel Grid.Row="2" Margin="0,14,0,12">
              <Button x:Name="RepMake" Style="{StaticResource AccentBtn}" Content="Make the report" Margin="0,0,8,0"/>
              <Button x:Name="RepCopy" Content="Copy" IsEnabled="False" Margin="0,0,12,0"/>
              <TextBlock x:Name="RepStatus" Style="{StaticResource Muted}" VerticalAlignment="Center" FontSize="13"/>
            </WrapPanel>
            <TextBox x:Name="RepText" Grid.Row="3" IsReadOnly="True" FontFamily="Consolas" FontSize="13" TextWrapping="NoWrap" AcceptsReturn="True"
                     VerticalScrollBarVisibility="Auto" HorizontalScrollBarVisibility="Auto" Padding="12,10" AutomationProperties.Name="Report text"/>
          </Grid>

          <!-- HELP -->
          <ScrollViewer x:Name="PageHelp" Visibility="Collapsed" VerticalScrollBarVisibility="Auto" HorizontalScrollBarVisibility="Disabled" Padding="26,20,26,26" Focusable="False">
            <StackPanel>
              <TextBlock Text="Help" Style="{StaticResource H1}"/>
              <TextBlock Style="{StaticResource Muted}" Margin="0,3,0,16" Text="The guides that came with this folder, and where the game writes its logs."/>
              <WrapPanel>
                <Button x:Name="TileLogs" Style="{StaticResource TileBtn}">
                  <StackPanel><TextBlock Text="&#xE838;" FontFamily="Segoe MDL2 Assets" FontSize="20" Foreground="#F59E0B"/><TextBlock Text="Logs folder" FontWeight="SemiBold" FontSize="15" Margin="0,8,0,0"/><TextBlock Text="%LOCALAPPDATA%\victory\logs" Style="{StaticResource Muted}" FontSize="12.5"/></StackPanel>
                </Button>
                <Button x:Name="TileGuide" Style="{StaticResource TileBtn}">
                  <StackPanel><TextBlock Text="&#xE7C3;" FontFamily="Segoe MDL2 Assets" FontSize="20" Foreground="#F59E0B"/><TextBlock Text="How to run" FontWeight="SemiBold" FontSize="15" Margin="0,8,0,0"/><TextBlock x:Name="TileGuideSub" Text="HOW-TO-RUN.md" Style="{StaticResource Muted}" FontSize="12.5"/></StackPanel>
                </Button>
                <Button x:Name="TileKbm" Style="{StaticResource TileBtn}">
                  <StackPanel><TextBlock Text="&#xE765;" FontFamily="Segoe MDL2 Assets" FontSize="20" Foreground="#F59E0B"/><TextBlock Text="Keyboard and mouse" FontWeight="SemiBold" FontSize="15" Margin="0,8,0,0"/><TextBlock Text="kbm.md" Style="{StaticResource Muted}" FontSize="12.5"/></StackPanel>
                </Button>
                <Button x:Name="TileFolder" Style="{StaticResource TileBtn}">
                  <StackPanel><TextBlock Text="&#xE8B7;" FontFamily="Segoe MDL2 Assets" FontSize="20" Foreground="#F59E0B"/><TextBlock Text="This folder" FontWeight="SemiBold" FontSize="15" Margin="0,8,0,0"/><TextBlock Text="Where Xiaohu-Launcher.cmd is" Style="{StaticResource Muted}" FontSize="12.5"/></StackPanel>
                </Button>
              </WrapPanel>
              <Border Style="{StaticResource Card}" Margin="0,4,12,14">
                <StackPanel>
                  <TextBlock Text="In the game" Style="{StaticResource H2}"/>
                  <TextBlock Style="{StaticResource Muted}" Margin="0,6,0,0" Text="F1: the settings menu (arrow keys pick and change, Enter does it). Its SAVE AND RESTART starts the game again by itself; the console window then closes, and the launcher comes back when the game has ended."/>
                  <TextBlock Style="{StaticResource Muted}" Margin="0,6,0,0" Text="F3: the stats panel (frame rate, frame generation, memory)."/>
                  <TextBlock Style="{StaticResource Muted}" Margin="0,6,0,0" Text="Keep the console window open while playing: it shows the game's messages, and closing it ends the game."/>
                </StackPanel>
              </Border>
              <Border Style="{StaticResource Card}" Margin="0,0,12,14">
                <StackPanel>
                  <TextBlock Text="In this window" Style="{StaticResource H2}"/>
                  <TextBlock Style="{StaticResource Muted}" Margin="0,6,0,0" Text="Ctrl+1 to Ctrl+4 (or Alt+P, Alt+S, Alt+R, Alt+H): the pages. Ctrl+Enter: PLAY. F5: read this PC again. Tab moves between controls, the arrow keys between the modes, Space or Enter presses."/>
                </StackPanel>
              </Border>
              <Border Style="{StaticResource Card}" Margin="0,0,12,0">
                <StackPanel>
                  <TextBlock Text="The console launchers still work" Style="{StaticResource H2}"/>
                  <TextBlock Style="{StaticResource Muted}" Margin="0,6,0,0" Text="PLAY_FRAMEGEN.cmd (the same modes as a menu), PLAY_16GB.cmd (the 16 GB RAM profile) and REPORT.cmd (the report) do what Xiaohu Launcher does. Xiaohu Launcher starts them for you."/>
                </StackPanel>
              </Border>
            </StackPanel>
          </ScrollViewer>
        </Grid>
      </Grid>

      <!-- Status bar -->
      <Border Grid.Row="2" Background="#080A0F" BorderBrush="#1A202D" BorderThickness="0,1,0,0" Padding="18,7">
        <Grid>
          <Grid.ColumnDefinitions><ColumnDefinition Width="*"/><ColumnDefinition Width="Auto"/></Grid.ColumnDefinitions>
          <TextBlock x:Name="StatusText" Foreground="#98A2B3" FontSize="12.5" TextTrimming="CharacterEllipsis" VerticalAlignment="Center" Text="Ready."/>
          <StackPanel Grid.Column="1" Orientation="Horizontal" Margin="16,0,0,0">
            <Ellipse x:Name="GameDot" Width="8" Height="8" Fill="#4A5266" VerticalAlignment="Center"/>
            <TextBlock x:Name="GameState" Text="Game not running" Margin="8,0,0,0" FontSize="12.5" Foreground="#98A2B3" VerticalAlignment="Center"/>
          </StackPanel>
        </Grid>
      </Border>
    </Grid>
  </Border>
</Window>
'@

$Xaml = $Xaml.Replace('@@SYSROWS@@', (($SysRows | ForEach-Object { New-SysRowXaml $_ }) -join "`r`n"))
$Xaml = $Xaml.Replace('@@MODECARDS@@', (($Modes | ForEach-Object { New-ModeCardXaml $_ }) -join "`r`n"))
$Xaml = $Xaml.Replace('@@PRESETS@@', $presetXaml)

try {
    $window = [Windows.Markup.XamlReader]::Parse($Xaml)
} catch {
    Show-Fatal "The launcher window could not be built: $($_.Exception.Message)`r`nPLAY_FRAMEGEN.cmd still works."
    exit 1
}
$ui = @{}
foreach ($m in [regex]::Matches($Xaml, 'x:Name="([A-Za-z0-9_]+)"')) {
    $n = $m.Groups[1].Value
    $el = $window.FindName($n)
    if ($null -ne $el) { $ui[$n] = $el }
}

# ---- Window helpers ---------------------------------------------------------------------------------------------

$BrushConv = New-Object Windows.Media.BrushConverter
function New-Brush([string]$Hex) { $b = $BrushConv.ConvertFromString($Hex); $b.Freeze(); $b }
$Brush = @{ ok = (New-Brush '#3FCF8E'); warn = (New-Brush '#F5B94A'); bad = (New-Brush '#FF6B6B'); none = (New-Brush '#4A5266'); accent = (New-Brush '#F59E0B')
    badge = (New-Brush '#222836'); dark = (New-Brush '#0B0E14'); white = (New-Brush '#FFFFFF'); text = (New-Brush '#E9ECF2'); run = (New-Brush '#3FCF8E')
    cardBg = (New-Brush '#131720'); cardBd = (New-Brush '#222938')
    okBg = (New-Brush '#0F221A'); okBd = (New-Brush '#245842')
    warnBg = (New-Brush '#241E14'); warnBd = (New-Brush '#5A4520'); warnText = (New-Brush '#F1DDB8')
    infoBg = (New-Brush '#1B160D'); infoBd = (New-Brush '#5C4114'); muted = (New-Brush '#98A2B3') }

function Set-Status([string]$Text) { if ($ui.StatusText) { $ui.StatusText.Text = $Text } }

function Set-Row([string]$Id, [string]$State, [string]$Value, [string]$Sub) {
    $ui["Dot$Id"].Fill = $Brush[$State]
    $ui["Val$Id"].Text = $Value
    $s = $ui["Sub$Id"]
    if ($Sub) { $s.Text = $Sub; $s.Visibility = 'Visible' } else { $s.Text = ''; $s.Visibility = 'Collapsed' }
}

function Format-GB([double]$MB) { ($MB / 1024).ToString('0.#', [Globalization.CultureInfo]::InvariantCulture) + ' GB' }

function Open-Path([string]$Path) {
    try { Start-Process -FilePath $Path | Out-Null; return $true }
    catch {
        # A .md file with no program for it: Notepad.
        try { Start-Process -FilePath 'notepad.exe' -ArgumentList "`"$Path`"" | Out-Null; return $true } catch { Set-Status "Could not open $Path"; return $false }
    }
}
function Open-Guide {
    $how = Join-Path $repo 'HOW-TO-RUN.md'
    if (-not (Test-Path -LiteralPath $how)) { $how = Join-Path $repo 'README.md' }
    if (Open-Path $how) { Set-Status "Opened $([IO.Path]::GetFileName($how))." }
}
function Open-Kbm {
    $k = Join-Path $repo 'kbm.md'
    if (Test-Path -LiteralPath $k) { if (Open-Path $k) { Set-Status 'Opened kbm.md (keyboard and mouse).' } } else { Set-Status 'kbm.md is not in this folder.' }
}
function Open-Logs {
    $logs = Join-Path $env:LOCALAPPDATA 'victory\logs'
    if (-not (Test-Path -LiteralPath $logs)) { Set-Status 'No logs yet: the game writes them in %LOCALAPPDATA%\victory\logs at its first start.'; $logs = Join-Path $env:LOCALAPPDATA 'victory' }
    if (Test-Path -LiteralPath $logs) { Start-Process -FilePath 'explorer.exe' -ArgumentList "`"$logs`"" | Out-Null }
}

# ---- Pages and layout -------------------------------------------------------------------------------------------

function Show-Page([string]$Name) {
    foreach ($p in 'PagePlay', 'PageSettings', 'PageReport', 'PageHelp') { $ui[$p].Visibility = if ($p -eq "Page$Name") { 'Visible' } else { 'Collapsed' } }
    if ($Name -eq 'Settings') { Update-SettingsUi -IfChanged }
}

# Side by side when there is room, one above the other when not (large text scaling, a small screen).
function Update-Layout([double]$Width = 0) {
    if ($Width -le 0) { $Width = $ui.Pages.ActualWidth }
    if ($Width -le 0) { return }
    $star = New-Object Windows.GridLength(1, [Windows.GridUnitType]::Star)
    $narrow = $Width -lt 860
    if ($narrow) {
        # One column: the modes first, this PC below them.
        $ui.PlayCol0.Width = $star; $ui.PlayCol1.Width = New-Object Windows.GridLength(0)
        [Windows.Controls.Grid]::SetColumn($ui.ModeColumn, 0); [Windows.Controls.Grid]::SetRow($ui.ModeColumn, 0)
        [Windows.Controls.Grid]::SetRow($ui.SysColumn, 1)
        $ui.SysColumn.Margin = New-Object Windows.Thickness(0, 10, 0, 0)
        $modesWidth = $Width - 52
    } else {
        $ui.PlayCol0.Width = New-Object Windows.GridLength(330); $ui.PlayCol1.Width = $star
        [Windows.Controls.Grid]::SetColumn($ui.ModeColumn, 1); [Windows.Controls.Grid]::SetRow($ui.ModeColumn, 0)
        [Windows.Controls.Grid]::SetRow($ui.SysColumn, 0)
        $ui.SysColumn.Margin = New-Object Windows.Thickness(0, 0, 24, 0)
        $modesWidth = $Width - 52 - 354
    }
    $ui.ModeGrid.Columns = if ($modesWidth -lt 480) { 1 } else { 2 }
    $ui.PlayNote.Visibility = if ($Width -lt 760) { 'Collapsed' } else { 'Visible' }
    if ($Width -lt 900) {
        $ui.SetCol0.Width = $star; $ui.SetCol1.Width = New-Object Windows.GridLength(0)
        [Windows.Controls.Grid]::SetColumn($ui.SetRight, 0); [Windows.Controls.Grid]::SetRow($ui.SetRight, 1)
        $ui.SetLeft.Margin = New-Object Windows.Thickness(0, 0, 0, 14)
    } else {
        $ui.SetCol0.Width = $star; $ui.SetCol1.Width = New-Object Windows.GridLength(380)
        [Windows.Controls.Grid]::SetColumn($ui.SetRight, 1); [Windows.Controls.Grid]::SetRow($ui.SetRight, 0)
        $ui.SetLeft.Margin = New-Object Windows.Thickness(0, 0, 16, 0)
    }
}

# ---- Modes ------------------------------------------------------------------------------------------------------

$script:Mode = '3'
$script:ModeFromUser = $false
$script:Recommended = ''

function Get-ModeInfo([string]$Id) { $Modes | Where-Object { $_.Id -eq $Id } | Select-Object -First 1 }

function Update-ModeVisuals {
    foreach ($m in $Modes) {
        $on = $m.Id -eq $script:Mode
        $ui["Badge$($m.Id)"].Background = if ($on) { $Brush.accent } else { $Brush.badge }
        $ui["BadgeText$($m.Id)"].Foreground = if ($on) { $Brush.dark } else { $Brush.text }
        $ui["ForPc$($m.Id)"].Visibility = if ($m.Id -eq $script:Recommended) { 'Visible' } else { 'Collapsed' }
    }
    $info = Get-ModeInfo $script:Mode
    $label = if ($script:Mode -eq '16') { '16 GB RAM profile' } else { "Mode $($script:Mode)" }
    $ui.PlaySummary.Text = "${label}: $($info.Title)"
    $how = if ($script:Mode -eq '16') { 'PLAY_16GB.cmd' } else { "PLAY_FRAMEGEN.cmd $($script:Mode)" }
    $ui.PlayNote.Text = "Starts $how in a console window with the game's messages: keep it open while playing. In the game: F1 settings menu, F3 stats panel."
}

function Select-Mode([string]$Id, [switch]$FromUser) {
    if ($ModeIds -notcontains $Id) { return }
    $script:Mode = $Id
    if ($FromUser) { $script:ModeFromUser = $true }
    $rb = $ui["Mode$Id"]
    if (-not $rb.IsChecked) { $script:Selecting = $true; $rb.IsChecked = $true; $script:Selecting = $false }
    Update-ModeVisuals
}

function Save-Mode {
    try { $h = Read-LauncherIni $script:SettingsDir; $h['mode'] = $script:Mode; Write-LauncherIni $script:SettingsDir $h } catch { Set-Status "Could not save launcher.ini: $($_.Exception.Message)" }
}

# ---- This PC ----------------------------------------------------------------------------------------------------

$script:Readings = $null
$script:ShaderStatus = $null
function Show-ShaderStatus($s) {
    $script:ShaderStatus = $s
    if (-not $s) {
        $ui.ShaderCard.Background = $Brush.cardBg; $ui.ShaderCard.BorderBrush = $Brush.cardBd
        $ui.ShaderDot.Fill = $Brush.none; $ui.SetShaderDot.Fill = $Brush.none
        $ui.ShaderPill.Style = $ui.RootBorder.FindResource('Pill')
        $ui.ShaderPillText.Text = 'UNAVAILABLE'
        $ui.ShaderHashPill.Visibility = 'Collapsed'
        $ui.ShaderTitle.Text = 'Shaders: status unavailable'
        $ui.ShaderDetail.Text = 'Build victory.exe first (or press F5) to check shader cache status.'
        $ui.ShaderDetail.Visibility = 'Visible'
        $ui.SetShaderBox.Background = $Brush.cardBg; $ui.SetShaderBox.BorderBrush = $Brush.cardBd
        $ui.SetShaderText.Text = 'Shader status unavailable (victory.exe not built yet).'
        $ui.SetShaderText.Foreground = $Brush.muted
        $ui.PreloadBtn.Style = $ui.RootBorder.FindResource('Btn')
        $ui.SetPreloadBtn.Style = $ui.RootBorder.FindResource('Btn')
        return
    }
    $state = [string]$s.State
    $short = [string]$s.Short
    if ($short) {
        $ui.ShaderHashText.Text = "hash $short"
        $ui.ShaderHashPill.Visibility = 'Visible'
    } else {
        $ui.ShaderHashPill.Visibility = 'Collapsed'
    }
    switch ($state) {
        'UpToDate' {
            $ui.ShaderCard.Background = $Brush.okBg; $ui.ShaderCard.BorderBrush = $Brush.okBd
            $ui.ShaderDot.Fill = $Brush.ok; $ui.SetShaderDot.Fill = $Brush.ok
            $ui.ShaderPill.Style = $ui.RootBorder.FindResource('PillOk')
            $ui.ShaderPillText.Text = 'UP TO DATE'
            $ui.SetShaderBox.Background = $Brush.okBg; $ui.SetShaderBox.BorderBrush = $Brush.okBd
            $ui.SetShaderText.Foreground = $Brush.text
            $ui.PreloadBtn.Style = $ui.RootBorder.FindResource('Btn')
            $ui.SetPreloadBtn.Style = $ui.RootBorder.FindResource('Btn')
        }
        'Changed' {
            $ui.ShaderCard.Background = $Brush.warnBg; $ui.ShaderCard.BorderBrush = $Brush.warnBd
            $ui.ShaderDot.Fill = $Brush.warn; $ui.SetShaderDot.Fill = $Brush.warn
            $ui.ShaderPill.Style = $ui.RootBorder.FindResource('PillWarn')
            $ui.ShaderPillText.Text = 'SHADERS CHANGED'
            $ui.SetShaderBox.Background = $Brush.warnBg; $ui.SetShaderBox.BorderBrush = $Brush.warnBd
            $ui.SetShaderText.Foreground = $Brush.warnText
            $ui.PreloadBtn.Style = $ui.RootBorder.FindResource('AccentBtn')
            $ui.SetPreloadBtn.Style = $ui.RootBorder.FindResource('AccentBtn')
        }
        'NotPreloaded' {
            $ui.ShaderCard.Background = $Brush.infoBg; $ui.ShaderCard.BorderBrush = $Brush.infoBd
            $ui.ShaderDot.Fill = $Brush.accent; $ui.SetShaderDot.Fill = $Brush.accent
            $ui.ShaderPill.Style = $ui.RootBorder.FindResource('PillAccent')
            $ui.ShaderPillText.Text = if ($s.LegacyWarm) { 'WARM CACHE' } else { 'NOT PRELOADED' }
            $ui.SetShaderBox.Background = $Brush.infoBg; $ui.SetShaderBox.BorderBrush = $Brush.infoBd
            $ui.SetShaderText.Foreground = $Brush.text
            $ui.PreloadBtn.Style = $ui.RootBorder.FindResource('AccentBtn')
            $ui.SetPreloadBtn.Style = $ui.RootBorder.FindResource('AccentBtn')
        }
        default {
            $ui.ShaderCard.Background = $Brush.cardBg; $ui.ShaderCard.BorderBrush = $Brush.cardBd
            $ui.ShaderDot.Fill = $Brush.none; $ui.SetShaderDot.Fill = $Brush.none
            $ui.ShaderPill.Style = $ui.RootBorder.FindResource('Pill')
            $ui.ShaderPillText.Text = 'UNAVAILABLE'
            $ui.SetShaderBox.Background = $Brush.cardBg; $ui.SetShaderBox.BorderBrush = $Brush.cardBd
            $ui.SetShaderText.Foreground = $Brush.muted
            $ui.PreloadBtn.Style = $ui.RootBorder.FindResource('Btn')
            $ui.SetPreloadBtn.Style = $ui.RootBorder.FindResource('Btn')
        }
    }
    $ui.ShaderTitle.Text = [string]$s.Summary
    if ($s.Detail) { $ui.ShaderDetail.Text = [string]$s.Detail; $ui.ShaderDetail.Visibility = 'Visible' }
    else { $ui.ShaderDetail.Text = ''; $ui.ShaderDetail.Visibility = 'Collapsed' }
    $setLine = if ($state -eq 'UpToDate') { [string]$s.Summary }
    elseif ($s.Detail) { "$([string]$s.Summary) -- $([string]$s.Detail)" }
    else { [string]$s.Summary }
    $ui.SetShaderText.Text = $setLine
}

function Start-ShaderStatusRefresh {
    $ui.ShaderPillText.Text = 'CHECKING'
    $ui.SetShaderText.Text = 'Checking shader cache status...'
    Start-Background $ReadShaders @($scripts, $repo, (Join-Path $script:SettingsDir $SettingsName)) { param($s, $err) Show-ShaderStatus $s }
}

function Start-Readings {
    foreach ($r in $SysRows) { Set-Row $r.Id 'none' 'reading...' '' }
    $ui.RecTitle.Text = 'Reading this PC...'; $ui.RecWhy.Text = ''; $ui.RecUse.IsEnabled = $false
    $ui.CheckList.ItemsSource = $null
    $ui.ShaderPillText.Text = 'CHECKING'; $ui.ShaderTitle.Text = 'Checking shader cache...'; $ui.ShaderDetail.Visibility = 'Collapsed'
    $ui.SetShaderText.Text = 'Checking shader cache status...'
    Set-Status 'Reading this PC...'
    Start-Background $ReadPc @($scripts, $repo, (Join-Path $script:SettingsDir $SettingsName)) { param($r, $err) Show-Readings $r $err }
}

function Show-Readings($r, $err) {
    if (-not $r) { Set-Status "This PC could not be read: $err"; foreach ($x in $SysRows) { Set-Row $x.Id 'none' 'not read' '' }; return }
    $script:Readings = $r
    $limit = [int64]$r.Card8BelowMB
    # Card
    $gpuSub = @()
    $gpuState = 'ok'
    if ($r.CardMB -gt 0) {
        $gpuSub += "$(Format-GB $r.CardMB) of its own memory"
        if ($r.CardMB -lt $limit) { $gpuSub += 'under 10 GB: the 8 GB profile turns itself on'; $gpuState = 'warn' }
    } else { $gpuSub += 'its own memory not read' }
    if ($r.NoDlss) { $gpuSub += "no DLSS on this card: every mode runs as Series S with the game's upscaling"; $gpuState = 'warn' }
    if ($r.GpuName) { Set-Row 'Gpu' $gpuState $r.GpuName ($gpuSub -join '; ') } else { Set-Row 'Gpu' 'none' 'not read' ($gpuSub -join '; ') }
    # RAM
    if ($r.RamMB -gt 0) {
        $sub = @()
        if ($r.RamMB -lt 20480) { $sub += 'under 20 GB: automatic 16 GB RAM savings turn on (PLAY_16GB.cmd also available)' }
        elseif ($r.RamMB -lt 30720) { $sub += 'under 32 GB: expect more stutter than with 32 GB' }
        if ($r.CommitMB -gt 0) { $sub += "RAM and page file reach about $(Format-GB $r.CommitMB)$(if ($r.CommitMB -lt 61440) { ' (about 60 GB wanted)' })" }
        Set-Row 'Ram' $(if ($r.RamMB -ge 30720 -and ($r.CommitMB -eq 0 -or $r.CommitMB -ge 61440)) { 'ok' } else { 'warn' }) "$(Format-GB $r.RamMB)" ($sub -join '; ')
    } else { Set-Row 'Ram' 'none' 'not read' '' }
    # HAGS
    switch ($r.Hags) {
        'on' { Set-Row 'Hags' 'ok' 'On' '' }
        'default' { Set-Row 'Hags' 'ok' 'Default (on in Windows 11)' '' }
        'off' { Set-Row 'Hags' 'bad' 'Off' 'Frame generation needs it: Settings > System > Display > Graphics, then restart Windows.' }
        default { Set-Row 'Hags' 'none' 'Not read' '' }
    }
    # AVX2
    switch ($r.Avx2) {
        'yes' { Set-Row 'Cpu' 'ok' 'AVX2 present' '' }
        'ok' { Set-Row 'Cpu' 'ok' 'OK' 'scripts\cpu-check.ps1 found nothing in the way' }
        'no' { Set-Row 'Cpu' 'bad' 'No AVX2' 'This build needs a processor with AVX2 (most from 2013 on): the game cannot start on this one.' }
        default { Set-Row 'Cpu' 'none' 'Could not tell' 'An unknown never blocks the start.' }
    }
    # Game folder
    $ui.GameOpen.IsEnabled = [bool]$r.GameDir
    if ($r.GameDir) { Set-Row 'Game' 'ok' $r.GameDir $r.GameFrom }
    else {
        $sub = 'Browse to the folder with game_scarlett_master.exe: it is saved in game_dir.txt, as PLAY_FRAMEGEN.cmd saves it. (Not set, the console window asks for it.)'
        if ($r.GameTxtBad) { $sub = "game_dir.txt names a folder without the game: $($r.GameTxtBad). " + $sub }
        if ($r.TomlGame) { $sub += " victory.toml names $($r.TomlGame), but PLAY_FRAMEGEN.cmd reads game_dir.txt: Browse there to save it." }
        Set-Row 'Game' 'warn' 'Not set' $sub
    }
    # DLSS (Auto probes DLSS-G first and falls back to native AMD FSR 3 on stock RTX 20/30)
    $ui.VfgActions.Visibility = if ($r.VfgAuto -and -not $r.Vfg) { 'Visible' } else { 'Collapsed' }
    if ($r.NoDlss) { Set-Row 'Dlss' 'none' 'Not used on this card' $(if ($r.Fsr) { "AMD's FSR 3 files are present." } else { "AMD's FSR 3 files are fetched at the first start (about 30 MB)." }) }
    elseif ($r.Dlss -and $r.VfgAuto) {
        $vfgNote = if ($r.Vfg) { 'Optional NVIDIA VFG files present (Ada/Blackwell only).' } else { 'Optional NVIDIA VFG files not installed.' }
        Set-Row 'Dlss' 'ok' 'Present' "nvidia-sdk\Streamline present. $vfgNote"
    }
    elseif ($r.Dlss) { Set-Row 'Dlss' 'ok' 'Present' 'nvidia-sdk\Streamline (NVIDIA''s files, fetched once)' }
    else { Set-Row 'Dlss' 'warn' 'Not yet' 'Fetched from NVIDIA at the first start (about 70 MB), or now with Get-NVIDIA-DLSS.cmd.' }
    # victory.exe
    if ($r.Built) { Set-Row 'Built' 'ok' 'Built' "target\release\victory.exe, $($r.Built)" }
    else { Set-Row 'Built' 'warn' 'Not built yet' 'Built at the first start (a few minutes; needs Rust, see README.md).' }
    # Version
    $ui.VersionText.Text = if ($r.Version) { $r.Version } else { 'version not known' }
    # Checks not already said above (page file, free space, battery, power plan, the first start).
    $skip = '^(Memory: |16 GB RAM profile: |The card has |Hardware-accelerated GPU scheduling)'
    $ui.CheckList.ItemsSource = @($r.CheckLines | Where-Object { $_ -and $_ -notmatch $skip })
    # Recommendation: always recommend Mode 3 across all PCs for the best all-around smoothness and FPS.
    $script:Recommended = '3'
    $title = 'Mode 3: Series S + DLSS/FSR Quality + frame gen (Recommended)'
    $why = @('Recommended across all PCs for the best all-around smoothness and FPS (Mode 1 is optional for Series X 1440p).')
    if ($r.CardMB -gt 0 -and $r.CardMB -lt $limit) {
        $why += "This card has $(Format-GB $r.CardMB) of VRAM (under 10 GB): the 8 GB profile turns on automatically, and Mode 7 (LOW SPEC) is also available."
    }
    if ($r.RamMB -gt 0 -and $r.RamMB -lt 20480) {
        $why += "Windows sees $(Format-GB $r.RamMB) of RAM (under 20 GB): automatic 16 GB RAM savings turn on, and the 16 GB RAM profile (PLAY_16GB.cmd) is available for a strict memory budget (keep a 40 GB page file on an SSD)."
    }
    if ($r.NoDlss) { $why += 'This card has no DLSS: every mode runs as Series S with the game''s own upscaling.' }
    if ($r.VfgAuto -and $r.Vfg) {
        $why += 'Optional NVIDIA VFG files are installed (selectable in F1 > Frame Gen Type).'
    }
    if ($r.Hags -eq 'off') { $why += 'Turn GPU scheduling on first, or frame generation stays off.' }
    $ui.RecTitle.Text = $title; $ui.RecWhy.Text = ($why -join ' ')
    $ui.RecUse.IsEnabled = $script:Mode -ne $script:Recommended
    if (-not $script:ModeFromUser -and -not $script:ModeSaved) { Select-Mode $script:Recommended }
    Update-ModeVisuals
    $ui.RecUse.IsEnabled = $script:Mode -ne $script:Recommended
    Show-ShaderStatus $r.ShaderStatus
    $errs = @($r.Errors)
    Set-Status $(if ($errs.Count) { "This PC read, with gaps: $($errs -join '; ')" } else { 'This PC read.' })
}

# ---- Settings page ----------------------------------------------------------------------------------------------

$script:SetStamp = ''
function Get-SettingsPath { Join-Path $script:SettingsDir $SettingsName }
function Get-FileStamp([string]$Path) { try { if (Test-Path -LiteralPath $Path) { $i = Get-Item -LiteralPath $Path; "$($i.LastWriteTimeUtc.Ticks)/$($i.Length)" } else { 'none' } } catch { '' } }

function Update-SettingsUi([switch]$IfChanged) {
    $path = Get-SettingsPath
    $stamp = Get-FileStamp $path
    if ($IfChanged -and $stamp -eq $script:SetStamp) { return }
    $info = @{}
    $entries = Read-SettingsFile $path $info
    $script:SetStamp = $stamp
    $ui.SetPath.Text = $path
    $t = New-Object Data.DataTable
    foreach ($c in 'Raw', 'Name', 'Shown', 'Kind', 'Note') { [void]$t.Columns.Add($c) }
    $settings = @($entries | Where-Object { $_.Kind -eq 'setting' })
    $last = @{}
    for ($i = 0; $i -lt $settings.Count; $i++) { $last[$settings[$i].Name.ToUpperInvariant()] = $i }
    for ($i = 0; $i -lt $settings.Count; $i++) {
        $e = $settings[$i]
        $note = ''
        if ($last[$e.Name.ToUpperInvariant()] -ne $i) { $note = 'a later line of this name wins over this one' }
        elseif ($e.Name -cne $e.Name.ToUpperInvariant()) { $note = 'small letters: the F1 menu drops this line when it saves; change it to put it in capitals' }
        $kind = if ($e.Name -like 'VICTORY_MENU_*' -or $F1Vars.Contains($e.Name)) { 'F1 MENU' } else { 'SWITCH' }
        $shown = if ($e.Value -eq '') { '(empty: back to the default)' } else { $e.Value }
        [void]$t.Rows.Add($e.Raw, $e.Name, $shown, $kind, $note)
    }
    $ui.SetList.ItemsSource = $t.DefaultView
    $ui.SetEmpty.Visibility = if ($settings.Count) { 'Collapsed' } else { 'Visible' }
    $others = @($entries | Where-Object { $_.Kind -eq 'text' -and $_.Raw.Trim() }).Count
    $ui.SetCount.Text = "$($settings.Count) setting line(s)$(if ($others) { "; $others other line(s) (comments) kept as they are" })"
    $ui.SetFileState.Text = if (-not $info.Exists) { 'No file yet: the game uses its defaults. Adding a line makes the file here.' }
    elseif ($info.Bom) { 'Saved with a byte-order mark (Notepad''s "UTF-8 with BOM"): the next change here writes it as plain UTF-8.' }
    else { 'Plain UTF-8, as the game and the F1 menu read it.' }
    $ui.SetRemove.IsEnabled = $false
    $stray = @(Find-StraySettings $script:SettingsDir)
    $script:Stray = $stray
    if ($stray.Count) {
        $names = ($stray | ForEach-Object { $_.Substring($script:SettingsDir.Length).TrimStart('\') }) -join ', '
        $ui.StrayText.Text = "Found $names here. The game never reads that file: it reads only $SettingsName in this folder. Move its lines into $SettingsName (it is renamed afterwards so it is not taken twice)."
        $ui.StrayBox.Visibility = 'Visible'
    } else { $ui.StrayBox.Visibility = 'Collapsed' }
}

# A change: the file read again (the F1 menu may have saved since), changed, written, shown.
function Invoke-SettingsChange([scriptblock]$Change) {
    $path = Get-SettingsPath
    try {
        $entries = Read-SettingsFile $path
        $msg = & $Change $entries
        Write-SettingsFile $path $entries
        Update-SettingsUi
        $ui.SetStatus.Text = "$msg Saved to $path."
        Start-ShaderStatusRefresh
    } catch { $ui.SetStatus.Text = "Not saved: $($_.Exception.Message)" }
}

function Show-PasteResult($p, [switch]$Added) {
    $lines = @()
    if ($Added) { $lines += "Added or changed $($p.Good.Count) line(s)." } else { $lines += "$($p.Good.Count) good line(s)." }
    foreach ($g in $p.Good) {
        $v = if ($g.Value -eq '') { '(empty: back to the default)' } else { $g.Value }
        $lines += "  $($g.Name) = $v$(if ($g.Notes.Count) { "   ($($g.Notes -join ', '))" })"
    }
    if ($p.Bad.Count) {
        $lines += "$($p.Bad.Count) line(s) not taken:"
        foreach ($b in $p.Bad) { $lines += "  line $($b.Line): $($b.Why): $($b.Text)" }
    }
    if ($p.Skipped) { $lines += "$($p.Skipped) comment line(s) skipped." }
    $ui.PasteResult.Text = $lines -join "`n"
    $ui.PasteResult.Foreground = if ($p.Bad.Count) { $Brush.warn } else { New-Brush '#B9C0CE' }
}

# ---- Report page ------------------------------------------------------------------------------------------------

function Start-Report([switch]$NoSave) {
    $ps1 = Join-Path $scripts 'report.ps1'
    if (-not (Test-Path -LiteralPath $ps1)) { $ui.RepStatus.Text = 'scripts\report.ps1 is missing: extract the whole zip again.'; return }
    $ui.RepMake.IsEnabled = $false
    $ui.RepStatus.Text = 'Making the report (a few seconds)...'
    $extra = if ($NoSave) { '-NoSave' } else { '' }
    Start-Background $RunReport @((Get-ReportShell), $ps1, $extra) {
        param($r, $err)
        $ui.RepMake.IsEnabled = $true
        if (-not $r) { $ui.RepStatus.Text = "The report could not be made: $err"; return }
        $text = (("$($r.Out)" -split "`r?`n") | Where-Object { $_ -notmatch '^#< CLIXML' }) -join "`r`n"
        if (-not $text.Trim()) { $text = "$($r.Err)".Trim() }
        $ui.RepText.Text = $text.TrimEnd()
        $ui.RepCopy.IsEnabled = [bool]$text.Trim()
        $ui.RepStatus.Text = if ($text -match 'Also on the clipboard') { 'Done: saved as victory-report.txt and on the clipboard.' } elseif ($text.Trim()) { 'Done.' } else { 'The report came back empty.' }
        $script:ReportDone = $true
    }
}

# ---- Playing ----------------------------------------------------------------------------------------------------

$script:GameCmd = $null; $script:GameSeen = $false; $script:IdleSince = $null; $script:Minimized = $false
$GameTimer = New-Object Windows.Threading.DispatcherTimer
$GameTimer.Interval = [TimeSpan]::FromSeconds(2)

$script:PreloadCmd = $null; $script:PreloadStampBefore = ''; $script:PreloadRefreshed = $false
$PreloadTimer = New-Object Windows.Threading.DispatcherTimer
$PreloadTimer.Interval = [TimeSpan]::FromSeconds(2)

function Set-LaunchButtonsEnabled([bool]$Enabled) {
    $ui.PlayBtn.IsEnabled = $Enabled
    $ui.PreloadBtn.IsEnabled = $Enabled
    $ui.SetPreloadBtn.IsEnabled = $Enabled
}

function Set-GameState([string]$State, [string]$Text) {
    $ui.GameDot.Fill = $Brush[$State]; $ui.GameState.Text = $Text
}

function Start-Preload {
    if ($script:PreloadCmd -and -not $script:PreloadCmd.HasExited) { Set-Status 'Shader preload is already running (see the console window).'; return }
    if (Get-Process -Name victory -ErrorAction SilentlyContinue) { Set-Status 'The game or a preload is already running. Close it first.'; return }
    $c = Get-PlayCommand $script:Mode -Preload
    if (-not (Test-Path -LiteralPath $c.Path)) { Set-Status "$($c.File) is not in this folder. Extract the WHOLE zip, then start VIctory-Launcher.cmd from the extracted folder."; return }
    $pf = if ($script:ShaderStatus -and $script:ShaderStatus.PreloadedFile) { [string]$script:ShaderStatus.PreloadedFile } else { '' }
    $script:PreloadStampBefore = if ($pf) { Get-FileStamp $pf } else { '' }
    $script:PreloadRefreshed = $false
    try {
        $script:PreloadCmd = Start-Process -FilePath $env:ComSpec -ArgumentList $c.Arguments -WorkingDirectory $repo -PassThru
    } catch { Set-Status "Could not start shader preload ($($c.File)): $($_.Exception.Message)"; return }
    Set-LaunchButtonsEnabled $false
    Set-GameState 'warn' 'Preloading shaders (see the console window)'
    Set-Status 'Preloading shaders in a console window. The Shader Cache badge refreshes automatically when done.'
    $PreloadTimer.Start()
}

$PreloadTimer.Add_Tick({
        try {
            $pf = if ($script:ShaderStatus -and $script:ShaderStatus.PreloadedFile) { [string]$script:ShaderStatus.PreloadedFile } else { '' }
            if ($pf) {
                $nowStamp = Get-FileStamp $pf
                if ($nowStamp -ne $script:PreloadStampBefore) {
                    $script:PreloadStampBefore = $nowStamp
                    $script:PreloadRefreshed = $true
                    Start-ShaderStatusRefresh
                }
            }
            $cmdAlive = $script:PreloadCmd -and -not $script:PreloadCmd.HasExited
            $vic = @(Get-Process -Name victory -ErrorAction SilentlyContinue)
            if ($vic.Count) { Set-GameState 'warn' 'Preloading shaders (compiling...)'; return }
            if ($cmdAlive) {
                if (-not $script:PreloadRefreshed) {
                    $script:PreloadRefreshed = $true
                    Start-ShaderStatusRefresh
                }
                Set-GameState 'ok' 'Preload finished (close console window to continue)'
                return
            }
            $PreloadTimer.Stop()
            $script:PreloadCmd = $null
            Set-LaunchButtonsEnabled $true
            Set-GameState 'none' 'Game not running'
            Start-ShaderStatusRefresh
            Set-Status 'Shader preload finished. Shader cache status refreshed.'
        } catch { Set-Status "Watching shader preload: $($_.Exception.Message)" }
    })

function Start-Game {
    if ($script:PreloadCmd -and -not $script:PreloadCmd.HasExited) { Set-Status 'Wait for shader preload to finish before starting the game.'; return }
    $c = Get-PlayCommand $script:Mode
    if (-not (Test-Path -LiteralPath $c.Path)) { Set-Status "$($c.File) is not in this folder. Extract the WHOLE zip, then start Xiaohu-Launcher.cmd from the extracted folder."; return }
    if (Get-Process -Name victory -ErrorAction SilentlyContinue) { Set-Status 'The game is already running. Close it first.'; return }
    Save-Mode
    try {
        $script:GameCmd = Start-Process -FilePath $env:ComSpec -ArgumentList $c.Arguments -WorkingDirectory $repo -PassThru
    } catch { Set-Status "Could not start $($c.File): $($_.Exception.Message)"; return }
    $script:GameSeen = $false; $script:IdleSince = $null
    Set-LaunchButtonsEnabled $false
    Set-GameState 'warn' 'Starting (see the console window)'
    Set-Status "Started $($c.File)$(if ($script:Mode -ne '16') { " $($script:Mode)" }). The launcher comes back when the game has ended."
    $script:Minimized = $true
    $window.WindowState = 'Minimized'
    $GameTimer.Start()
}

# The .cmd's window, then the game (victory.exe); an F1 restart closes the window and starts the game again a few
# seconds later without one, so the launcher waits a little before it calls the game ended.
$GameTimer.Add_Tick({
        try {
            $cmdAlive = $script:GameCmd -and -not $script:GameCmd.HasExited
            $game = @(Get-Process -Name victory -ErrorAction SilentlyContinue)
            if ($game.Count) { $script:GameSeen = $true; $script:IdleSince = $null; Set-GameState 'run' 'Game running'; return }
            if ($cmdAlive) { $script:IdleSince = $null; Set-GameState 'warn' $(if ($script:GameSeen) { 'Game ended: the console window is still open' } else { 'Starting (see the console window)' }); return }
            if (-not $script:IdleSince) { $script:IdleSince = Get-Date }
            $grace = if ($script:GameSeen) { 25 } else { 0 }
            if (((Get-Date) - $script:IdleSince).TotalSeconds -lt $grace) { Set-GameState 'warn' 'Waiting (an F1 restart starts the game again)'; return }
            $GameTimer.Stop()
            Set-LaunchButtonsEnabled $true
            Set-GameState 'none' 'Game not running'
            Start-ShaderStatusRefresh
            Set-Status $(if ($script:GameSeen) { 'The game has ended. The Report page makes a report of that run.' } else { 'The console window was closed.' })
            if ($script:Minimized) { $script:Minimized = $false; $window.WindowState = 'Normal'; [void]$window.Activate() }
        } catch { Set-Status "Watching the game: $($_.Exception.Message)" }
    })

# ---- Wiring -----------------------------------------------------------------------------------------------------

$script:JobTimer = New-Object Windows.Threading.DispatcherTimer
$script:JobTimer.Interval = [TimeSpan]::FromMilliseconds(120)
$script:JobTimer.Add_Tick({ Invoke-JobPump; if ($script:Jobs.Count -eq 0) { $script:JobTimer.Stop() } })

$ui.MinBtn.Add_Click({ $window.WindowState = 'Minimized' })
$ui.MaxBtn.Add_Click({ $window.WindowState = if ($window.WindowState -eq 'Maximized') { 'Normal' } else { 'Maximized' } })
$ui.CloseBtn.Add_Click({ $window.Close() })
$window.Add_StateChanged({
        # A maximized window reaches past the screen by its border: kept inside.
        $max = $window.WindowState -eq 'Maximized'
        $ui.RootBorder.Margin = if ($max) { New-Object Windows.Thickness(7) } else { New-Object Windows.Thickness(0) }
        $ui.MaxBtn.Content = if ($max) { [string][char]0xE923 } else { [string][char]0xE922 }
    })
$window.Add_Activated({ if ($ui.PageSettings.Visibility -eq 'Visible') { Update-SettingsUi -IfChanged } })
$ui.Pages.Add_SizeChanged({ Update-Layout })

$ui.NavPlay.Add_Checked({ Show-Page 'Play' })
$ui.NavSettings.Add_Checked({ Show-Page 'Settings' })
$ui.NavReport.Add_Checked({ Show-Page 'Report' })
$ui.NavHelp.Add_Checked({ Show-Page 'Help' })
$ui.LinkLogs.Add_Click({ Open-Logs }); $ui.TileLogs.Add_Click({ Open-Logs })
$ui.LinkGuide.Add_Click({ Open-Guide }); $ui.TileGuide.Add_Click({ Open-Guide })
$ui.LinkKbm.Add_Click({ Open-Kbm }); $ui.TileKbm.Add_Click({ Open-Kbm })
$ui.TileFolder.Add_Click({ Start-Process -FilePath 'explorer.exe' -ArgumentList "`"$repo`"" | Out-Null })
if (-not (Test-Path -LiteralPath (Join-Path $repo 'HOW-TO-RUN.md'))) { $ui.TileGuideSub.Text = 'README.md (HOW-TO-RUN.md comes with the zip)' }

foreach ($m in $Modes) {
    $ui["Mode$($m.Id)"].Add_Checked({
            param($s, $e)
            if ($script:Selecting) { return }
            Select-Mode ([string]$s.Tag) -FromUser
            Save-Mode
            $ui.RecUse.IsEnabled = $script:Recommended -and $script:Mode -ne $script:Recommended
            Start-ShaderStatusRefresh
        })
}
$ui.RecUse.Add_Click({ if ($script:Recommended) { Select-Mode $script:Recommended -FromUser; Save-Mode; $ui.RecUse.IsEnabled = $false; Start-ShaderStatusRefresh } })
$ui.PlayBtn.Add_Click({ Start-Game })
$ui.PreloadBtn.Add_Click({ Start-Preload })
$ui.SetPreloadBtn.Add_Click({ Start-Preload })
$ui.CheckBtn.Add_Click({
        $c = Get-PlayCommand $script:Mode -Check
        if (Test-Path -LiteralPath $c.Path) { Start-Process -FilePath $env:ComSpec -ArgumentList $c.Arguments -WorkingDirectory $repo | Out-Null; Set-Status "Started $($c.File) check in a console window." }
        else { Set-Status "$($c.File) is not in this folder." }
    })
$ui.GameBrowse.Add_Click({
        $dlg = New-Object Microsoft.Win32.OpenFileDialog
        $dlg.Title = 'Pick game_scarlett_master.exe in your game folder'
        $dlg.Filter = 'The game (game_scarlett_master.exe)|game_scarlett_master.exe|All files (*.*)|*.*'
        $start = if ($script:Readings -and $script:Readings.GameDir) { $script:Readings.GameDir } elseif ($script:Readings -and $script:Readings.TomlGame) { $script:Readings.TomlGame } else { '' }
        if ($start -and (Test-Path -LiteralPath $start)) { $dlg.InitialDirectory = $start }
        if ($dlg.ShowDialog($window) -eq $true) {
            $folder = [IO.Path]::GetDirectoryName($dlg.FileName)
            $saved = Save-GameDir $repo $folder
            if ($saved) { Set-Status "Saved in game_dir.txt: $saved"; Start-Readings }
            else { Set-Status "No game_scarlett_master.exe with its data (shaders.rpf or MicrosoftGame.config) in $folder." }
        }
    })
$ui.GameOpen.Add_Click({ if ($script:Readings -and $script:Readings.GameDir) { Start-Process -FilePath 'explorer.exe' -ArgumentList "`"$($script:Readings.GameDir)`"" | Out-Null } })
$ui.VfgGet.Add_Click({
        $cmd = Join-Path $repo 'Get-NVIDIA-VFG.cmd'
        if (Test-Path -LiteralPath $cmd) {
            Start-Process -FilePath $env:ComSpec -ArgumentList "/c `"`"$cmd`"`"" -WorkingDirectory $repo | Out-Null
            Set-Status 'Started Get-NVIDIA-VFG.cmd in a console window. Press F5 when it finishes.'
        } else { Set-Status 'Get-NVIDIA-VFG.cmd is not in this folder.' }
    })

$ui.SetOpenFolder.Add_Click({
        $p = Get-SettingsPath
        if (Test-Path -LiteralPath $p) { Start-Process -FilePath 'explorer.exe' -ArgumentList "/select,`"$p`"" | Out-Null }
        else { Start-Process -FilePath 'explorer.exe' -ArgumentList "`"$($script:SettingsDir)`"" | Out-Null }
    })
$ui.SetReload.Add_Click({ Update-SettingsUi; $ui.SetStatus.Text = 'Read again.'; Start-ShaderStatusRefresh })
$ui.SetList.Add_SelectionChanged({
        $row = $ui.SetList.SelectedItem
        $ui.SetRemove.IsEnabled = $null -ne $row
        if ($row) {
            $ui.SetName.Text = [string]$row.Row['Name']
            $e = ConvertTo-SettingEntry ([string]$row.Row['Raw'])
            $ui.SetValue.Text = $e.Value
        }
    })
$ui.SetAdd.Add_Click({
        $r = ConvertFrom-SettingLine ("$($ui.SetName.Text)=$($ui.SetValue.Text)")
        if (-not $r.Ok) { $ui.SetStatus.Text = "Not added: $($r.Why)."; return }
        Invoke-SettingsChange { param($en) $how = Set-SettingEntry $en $r.Name $r.Value; "$($r.Name) $how$(if ($r.Value -eq '') { ' (empty: back to the default)' })$(if ($r.Notes.Count) { " ($($r.Notes -join ', '))" })." }
    })
$ui.SetRemove.Add_Click({
        $row = $ui.SetList.SelectedItem
        if (-not $row) { return }
        $raw = [string]$row.Row['Raw']; $name = [string]$row.Row['Name']
        Invoke-SettingsChange { param($en) if (Remove-SettingEntry $en $raw $name) { "Removed $name." } else { "$name was no longer in the file." } }
    })
$ui.SetClear.Add_Click({ $ui.SetName.Text = ''; $ui.SetValue.Text = ''; $ui.SetList.SelectedItem = $null })
$ui.PasteCheck.Add_Click({ Show-PasteResult (ConvertFrom-PastedLines $ui.PasteBox.Text) })
$ui.PasteAdd.Add_Click({
        $p = ConvertFrom-PastedLines $ui.PasteBox.Text
        if (-not $p.Good.Count) { Show-PasteResult $p; $ui.SetStatus.Text = 'Nothing to add.'; return }
        Invoke-SettingsChange { param($en) foreach ($g in $p.Good) { [void](Set-SettingEntry $en $g.Name $g.Value) }; "$($p.Good.Count) line(s) added or changed." }
        Show-PasteResult $p -Added
        if (-not $p.Bad.Count) { $ui.PasteBox.Text = '' }
    })
foreach ($pr in $Presets) {
    $ui[$pr.Id].Tag = $pr.Line
    $ui[$pr.Id].Add_Click({
            param($s, $e)
            $r = ConvertFrom-SettingLine ([string]$s.Tag)
            Invoke-SettingsChange { param($en) [void](Set-SettingEntry $en $r.Name $r.Value); "$($r.Name)=$($r.Value) added." }
        })
}
$ui.SetReset.Add_Click({
        $p = Get-SettingsPath
        if (-not (Test-Path -LiteralPath $p)) { $ui.SetStatus.Text = 'There is no file: the game already uses its defaults.'; return }
        $answer = [System.Windows.MessageBox]::Show($window, "Back to the defaults?`n`n$p is copied to victory-settings.backup-(date).txt first, then removed. Every line goes, the F1 menu's choices too.", 'Reset to defaults', 'YesNo', 'Warning')
        if ($answer -ne 'Yes') { return }
        try { $b = Reset-SettingsFile $p; Update-SettingsUi; $ui.SetStatus.Text = "Reset. The old file is kept as $([IO.Path]::GetFileName($b)) beside it."; Start-ShaderStatusRefresh }
        catch { $ui.SetStatus.Text = "Not reset: $($_.Exception.Message)" }
    })
$ui.StrayMerge.Add_Click({
        try { $n = Merge-StraySettings $script:SettingsDir $script:Stray; Update-SettingsUi; $ui.SetStatus.Text = "Moved $n line(s) into $SettingsName."; Start-ShaderStatusRefresh }
        catch { $ui.SetStatus.Text = "Not moved: $($_.Exception.Message)" }
    })

$ui.RepMake.Add_Click({ Start-Report })
$ui.RepCopy.Add_Click({
        for ($i = 0; $i -lt 5; $i++) {
            try { [Windows.Clipboard]::SetText($ui.RepText.Text); $ui.RepStatus.Text = 'Copied: paste it where you were asked for it.'; return } catch { Start-Sleep -Milliseconds 80 }
        }
        $ui.RepStatus.Text = 'The clipboard was busy: try Copy again.'
    })

$window.Add_PreviewKeyDown({
        param($s, $e)
        $K = [Windows.Input.Key]
        $ctrl = ([Windows.Input.Keyboard]::Modifiers -band [Windows.Input.ModifierKeys]::Control) -ne 0
        if ($e.Key -eq $K::F5) { Start-Readings; $e.Handled = $true; return }
        if (-not $ctrl) { return }
        if ($e.Key -eq $K::D1 -or $e.Key -eq $K::NumPad1) { $ui.NavPlay.IsChecked = $true; $e.Handled = $true }
        elseif ($e.Key -eq $K::D2 -or $e.Key -eq $K::NumPad2) { $ui.NavSettings.IsChecked = $true; $e.Handled = $true }
        elseif ($e.Key -eq $K::D3 -or $e.Key -eq $K::NumPad3) { $ui.NavReport.IsChecked = $true; $e.Handled = $true }
        elseif ($e.Key -eq $K::D4 -or $e.Key -eq $K::NumPad4) { $ui.NavHelp.IsChecked = $true; $e.Handled = $true }
        elseif ($e.Key -eq $K::Enter) { if ($ui.PagePlay.Visibility -eq 'Visible' -and $ui.PlayBtn.IsEnabled) { Start-Game; $e.Handled = $true } }
    })

# ---- Start ------------------------------------------------------------------------------------------------------

function Initialize-Window {
    $ini = Read-LauncherIni $script:SettingsDir
    $script:ModeSaved = $ModeIds -contains $ini['mode']
    Select-Mode $(if ($script:ModeSaved) { $ini['mode'] } else { '3' })
    Update-SettingsUi
    Start-Readings
}

# Never larger than the screen's work area (large text scaling on a small screen).
try {
    $wa = [System.Windows.SystemParameters]::WorkArea
    $window.Width = [Math]::Max(720, [Math]::Min(1200, $wa.Width - 24))
    $window.Height = [Math]::Max(460, [Math]::Min(800, $wa.Height - 24))
} catch { }

# ---- Self-test --------------------------------------------------------------------------------------------------

function Invoke-SelfTest {
    $fails = New-Object System.Collections.Generic.List[string]
    $check = { param($cond, [string]$what) if ($cond) { Write-Host "ok: $what" } else { Write-Host "FAIL: $what"; $fails.Add($what) } }
    Write-Host "self-test under $(if ($PSVersionTable.PSEdition -eq 'Core') { 'pwsh' } else { 'Windows PowerShell' }) $($PSVersionTable.PSVersion)"
    & $check ($null -ne $window) 'window built from the XAML'
    $need = @('RootBorder', 'VersionText', 'NavPlay', 'NavSettings', 'NavReport', 'NavHelp', 'PlayBtn', 'CheckBtn', 'RecTitle', 'RecUse', 'CheckList', 'ModeGrid',
        'ShaderCard', 'ShaderDot', 'ShaderPill', 'ShaderPillText', 'ShaderHashPill', 'ShaderHashText', 'ShaderTitle', 'ShaderDetail', 'PreloadBtn',
        'SetShaderBox', 'SetShaderDot', 'SetShaderText', 'SetPreloadBtn',
        'SetPath', 'SetList', 'SetName', 'SetValue', 'SetAdd', 'SetRemove', 'PasteBox', 'PasteAdd', 'SetReset', 'StrayBox', 'RepMake', 'RepCopy', 'RepText',
        'LinkLogs', 'LinkGuide', 'LinkKbm', 'GameBrowse', 'StatusText', 'GameState')
    $need += @($SysRows | ForEach-Object { "Val$($_.Id)" }) + @($Modes | ForEach-Object { "Mode$($_.Id)" }) + @($Presets | ForEach-Object { $_.Id })
    $missing = @($need | Where-Object { -not $ui.ContainsKey($_) })
    & $check ($missing.Count -eq 0) "all $($need.Count) named elements found$(if ($missing.Count) { ": missing $($missing -join ', ')" })"
    & $check (@($Modes).Count -eq 8 -and (Test-Path -LiteralPath (Join-Path $repo 'PLAY_FRAMEGEN.cmd')) -and (Test-Path -LiteralPath (Join-Path $repo 'PLAY_16GB.cmd'))) '8 mode cards; PLAY_FRAMEGEN.cmd and PLAY_16GB.cmd are here'
    & $check ($window.Title -eq 'Xiaohu Launcher' -and (Test-Path -LiteralPath (Join-Path $repo 'Xiaohu-Launcher.cmd'))) 'Xiaohu Launcher branding and Xiaohu-Launcher.cmd present'
    $ascii = [IO.File]::ReadAllBytes($PSCommandPath) | Where-Object { $_ -gt 127 } | Select-Object -First 1
    & $check ($null -eq $ascii) 'this file is ASCII only'

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('victory-launcher-selftest-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory -Force $tmp | Out-Null
    $realDir = $script:SettingsDir
    try {
        # What PLAY and Preload Shaders run.
        $c3 = Get-PlayCommand '3'; $c16 = Get-PlayCommand '16'; $cc = Get-PlayCommand '7' -Check
        $cp3 = Get-PlayCommand '3' -Preload; $cp16 = Get-PlayCommand '16' -Preload
        & $check ($c3.Arguments -ceq "/c `"`"$(Join-Path $repo 'PLAY_FRAMEGEN.cmd')`" 3`"") "mode 3 runs: cmd $($c3.Arguments)"
        & $check ($c16.Arguments -ceq "/c `"`"$(Join-Path $repo 'PLAY_16GB.cmd')`"`"") "16 GB runs: cmd $($c16.Arguments)"
        & $check ($cc.Arguments -like '*PLAY_FRAMEGEN.cmd" check"') 'Check setup runs PLAY_FRAMEGEN.cmd check'
        & $check ($cp3.Arguments -ceq "/c `"`"$(Join-Path $repo 'PLAY_FRAMEGEN.cmd')`" preload 3`"") "Preload Shaders (mode 3) runs: cmd $($cp3.Arguments)"
        & $check ($cp16.Arguments -ceq "/c `"`"$(Join-Path $repo 'PLAY_FRAMEGEN.cmd')`" preload`"") "Preload Shaders (16 GB) runs: cmd $($cp16.Arguments)"

        # Shader cache status states & preloaded-keys.txt multi-key dedup on a TEMP cache folder.
        . (Join-Path $scripts 'launch-checks.ps1')
        $cacheTmp = Join-Path $tmp 'shader-cache'
        $pipeTmp = Join-Path $cacheTmp 'pipelines'
        New-Item -ItemType Directory -Force $pipeTmp | Out-Null
        $kOff = 'a' * 64; $kOn = 'b' * 64; $kNew = 'c' * 64
        $stNone = Get-ShaderPreloadStatus -Hash $kOff -CacheDir $cacheTmp -LegacyHits 0
        & $check ($stNone.State -eq 'NotPreloaded' -and -not $stNone.LegacyWarm -and $stNone.Short -eq 'aaaaaaaa') 'shader status: NotPreloaded when preloaded-keys.txt missing'
        $stLegacy = Get-ShaderPreloadStatus -Hash $kOff -CacheDir $cacheTmp -LegacyHits 4
        & $check ($stLegacy.State -eq 'NotPreloaded' -and $stLegacy.LegacyWarm) 'shader status: LegacyWarm detected when pre-stamp disk entries match'
        $pkFile = Join-Path $pipeTmp 'preloaded-keys.txt'
        [IO.File]::WriteAllText($pkFile, "$kOff`r`n$($kOff.ToUpperInvariant())`r`nnot-a-key`r`n", (New-Object Text.UTF8Encoding($false)))
        $rk1 = @(Read-PreloadedShaderKeys $pkFile)
        & $check ($rk1.Count -eq 1 -and $rk1[0] -eq $kOff) 'preloaded-keys.txt read deduplicates and ignores malformed lines'
        $stOk = Get-ShaderPreloadStatus -Hash $kOff -CacheDir $cacheTmp
        & $check ($stOk.State -eq 'UpToDate' -and $stOk.Summary -like '*Preloaded & up to date*aaaaaaaa*') 'shader status: UpToDate when hash is recorded'
        $stChanged = Get-ShaderPreloadStatus -Hash $kOn -CacheDir $cacheTmp
        & $check ($stChanged.State -eq 'Changed' -and $stChanged.Detail -like '*Shaders changed since last preload*') 'shader status: Changed when older hash recorded but current absent'
        # Multi-key RT-OFF + RT-ON switching: both recorded -> neither nags.
        [IO.File]::WriteAllText($pkFile, "$kOff`n$kOn`n", (New-Object Text.UTF8Encoding($false)))
        $stBothOff = Get-ShaderPreloadStatus -Hash $kOff -CacheDir $cacheTmp
        $stBothOn = Get-ShaderPreloadStatus -Hash $kOn -CacheDir $cacheTmp
        $stThird = Get-ShaderPreloadStatus -Hash $kNew -CacheDir $cacheTmp
        & $check ($stBothOff.State -eq 'UpToDate' -and $stBothOn.State -eq 'UpToDate' -and $stThird.State -eq 'Changed') 'preloaded-keys.txt multi-key remembers both RT-OFF and RT-ON profiles'
        Show-ShaderStatus $stChanged
        & $check ($ui.ShaderPillText.Text -eq 'SHADERS CHANGED' -and $ui.ShaderHashText.Text -eq 'hash bbbbbbbb') 'UI updates to SHADERS CHANGED badge'
        Show-ShaderStatus $stOk
        & $check ($ui.ShaderPillText.Text -eq 'UP TO DATE' -and $ui.ShaderTitle.Text -like '*Preloaded & up to date*') 'UI updates to UP TO DATE badge'

        # victory-settings.txt round trip on a TEMP folder.
        $script:SettingsDir = $tmp
        $sp = Get-SettingsPath
        & $check ([IO.Path]::GetFileName($sp) -ceq 'victory-settings.txt' -and [IO.Path]::GetDirectoryName($sp) -eq $tmp) "settings path: $sp"
        & $check ([IO.Path]::GetDirectoryName((Join-Path $realDir $SettingsName)) -eq $repo) "the real file's place is PLAY_FRAMEGEN.cmd's folder: $(Join-Path $realDir $SettingsName)"
        $bom = [byte[]](0xEF, 0xBB, 0xBF)
        $body = "# Saved by the F1 menu; applied over the play settings at every start (an empty value: unset).`r`nVICTORY_MENU_DLSS=quality`r`nVICTORY_MENU_FRAMEGEN=2`nVICTORY_WATER_LIGHT=0`r`nVICTORY_EMPTY=`r`n  VICTORY_SPACED = 5 `r`nvictory_lower=1`r`nVICTORY_DUP=1`r`nVICTORY_DUP=2`r`nnot a setting line`r`n"
        [IO.File]::WriteAllBytes($sp, [byte[]]($bom + [Text.Encoding]::UTF8.GetBytes($body)))
        $info = @{}
        $en = Read-SettingsFile $sp $info
        & $check ($info.Bom -and $en.Count -eq 10 -and @($en | Where-Object Kind -eq 'setting').Count -eq 8) "read: BOM seen, 10 lines, 8 settings (got $($en.Count) / $(@($en | Where-Object Kind -eq 'setting').Count))"
        & $check (($en | Where-Object Name -eq 'VICTORY_MENU_DLSS').Value -eq 'quality' -and ($en | Where-Object Name -eq 'VICTORY_SPACED').Value -eq '5') 'read: values trimmed, as play-foxhound.ps1 takes them'
        [void](Set-SettingEntry $en 'VICTORY_NEW' '7')
        [void](Set-SettingEntry $en 'victory_water_light' '1')
        [void](Set-SettingEntry $en 'VICTORY_DUP' '3')
        [void](Set-SettingEntry $en 'VICTORY_UNSET' '')
        $paste = ConvertFrom-PastedLines "VICTORY_A=1`r`nset VICTORY_B=2`r`n`$env:VICTORY_C='3'`r`nvictory_d=4`r`nVICTORY_E=`"x y`"`r`nFOO=1`r`nVICTORY_F`r`n# a comment`r`nVICTORY G=1`r`n`r`nset `"VICTORY_H=8`"`r`nVICTORY_I="
        & $check ($paste.Good.Count -eq 7 -and $paste.Bad.Count -eq 3 -and $paste.Skipped -eq 1) "paste check: 7 good, 3 bad, 1 comment (got $($paste.Good.Count) / $($paste.Bad.Count) / $($paste.Skipped))"
        foreach ($b in $paste.Bad) { Write-Host "     not taken: line $($b.Line) '$($b.Text)': $($b.Why)" }
        foreach ($g in $paste.Good) { [void](Set-SettingEntry $en $g.Name $g.Value) }
        [void](Remove-SettingEntry $en '  VICTORY_SPACED = 5 ' 'VICTORY_SPACED')
        Write-SettingsFile $sp $en
        $bytes = [IO.File]::ReadAllBytes($sp)
        $text = [Text.Encoding]::UTF8.GetString($bytes)
        & $check (-not ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)) 'written without a byte-order mark'
        & $check (($text -replace "`r`n", '') -notmatch "[`r`n]" -and $text.EndsWith("`r`n")) 'written with CRLF line ends only'
        $lines = $text -split "`r`n"
        foreach ($want in @('# Saved by the F1 menu; applied over the play settings at every start (an empty value: unset).', 'VICTORY_MENU_DLSS=quality', 'VICTORY_MENU_FRAMEGEN=2',
                'VICTORY_EMPTY=', 'victory_lower=1', 'not a setting line', 'VICTORY_WATER_LIGHT=1', 'VICTORY_DUP=3', 'VICTORY_NEW=7', 'VICTORY_UNSET=', 'VICTORY_A=1', 'VICTORY_B=2',
                'VICTORY_C=3', 'VICTORY_D=4', 'VICTORY_E=x y', 'VICTORY_H=8', 'VICTORY_I=')) {
            & $check ($lines -ccontains $want) "line kept/written: $want"
        }
        & $check (@($lines | Where-Object { $_ -match '^VICTORY_DUP=' }).Count -eq 1 -and -not ($lines -match 'VICTORY_SPACED')) 'duplicate name left once; removed line gone'
        # As play-foxhound.ps1 reads it (its loop, Get-Content and its pattern).
        $menu = [ordered]@{}
        foreach ($line in Get-Content -LiteralPath $sp) { if ($line -match '^\s*(VICTORY_[A-Z0-9_]+)\s*=(.*)$') { $menu[$Matches[1]] = $Matches[2].Trim() } }
        & $check ($menu['VICTORY_MENU_DLSS'] -eq 'quality' -and $menu['VICTORY_WATER_LIGHT'] -eq '1' -and $menu.Contains('VICTORY_EMPTY') -and $menu['VICTORY_EMPTY'] -eq '' -and $menu['VICTORY_NEW'] -eq '7' -and $menu['VICTORY_E'] -eq 'x y') 'play-foxhound.ps1 reads back what was written (an empty value stays an unset)'
        $threw = $false
        try { Write-SettingsFile (Join-Path $tmp 'victory-settings.txt.txt') $en } catch { $threw = $true }
        & $check $threw 'refuses to write any other name (victory-settings.txt.txt)'
        & $check (-not (Test-Path -LiteralPath (Join-Path $tmp 'victory-settings.txt.txt')) -and -not (Test-Path -LiteralPath (Join-Path $tmp 'victory-settings.launcher-tmp.txt'))) 'no .txt.txt and no temporary file left'
        # A tester's victory-settings.txt.txt: found, its lines moved in, renamed.
        [IO.File]::WriteAllText((Join-Path $tmp 'victory-settings.txt.txt'), "VICTORY_STRAY=1`r`n")
        $stray = @(Find-StraySettings $tmp)
        & $check ($stray.Count -eq 1) 'a victory-settings.txt.txt is found'
        $moved = Merge-StraySettings $tmp $stray
        $after = Read-SettingsFile $sp
        & $check ($moved -eq 1 -and ($after | Where-Object Name -eq 'VICTORY_STRAY').Value -eq '1' -and -not (Test-Path -LiteralPath (Join-Path $tmp 'victory-settings.txt.txt'))) 'its line moved into victory-settings.txt; it is renamed'
        # The window's list from this file.
        Update-SettingsUi
        $shown = @($ui.SetList.ItemsSource).Count
        & $check ($shown -eq @($after | Where-Object Kind -eq 'setting').Count -and $ui.SetPath.Text -eq $sp) "Settings page lists the file's $shown setting lines"
        # Reset: a backup first, then no file.
        $before = (Get-FileHash -LiteralPath $sp).Hash
        $backup = Reset-SettingsFile $sp
        & $check ($backup -and (Test-Path -LiteralPath $backup) -and (Get-FileHash -LiteralPath $backup).Hash -eq $before -and -not (Test-Path -LiteralPath $sp) -and [IO.Path]::GetFileName($backup) -like 'victory-settings.backup-*.txt') "reset backs up first ($([IO.Path]::GetFileName($backup))), then removes the file"
        & $check (@(Get-ChildItem -LiteralPath $tmp -File | Where-Object { $_.Name -like '*.txt.txt' }).Count -eq 0) 'never a .txt.txt in the folder'
        # A real file, if there is one: a TEMP copy read and written back loses nothing.
        $real = Join-Path $realDir $SettingsName
        if (Test-Path -LiteralPath $real) {
            $copyDir = Join-Path $tmp 'real'; New-Item -ItemType Directory -Force $copyDir | Out-Null
            $copy = Join-Path $copyDir $SettingsName
            Copy-Item -LiteralPath $real -Destination $copy
            $a = Read-SettingsFile $copy; Write-SettingsFile $copy $a; $b = Read-SettingsFile $copy
            & $check ((($a | ForEach-Object { $_.Raw }) -join "`n") -ceq (($b | ForEach-Object { $_.Raw }) -join "`n")) "this folder's victory-settings.txt ($(@($a | Where-Object Kind -eq 'setting').Count) settings), copied to TEMP, survives a write unchanged"
            $script:SettingsDir = $copyDir
            Update-SettingsUi
        } else { Write-Host 'ok: (no victory-settings.txt in this folder: the real-file copy test is left out)' }
        # launcher.ini and game_dir.txt.
        Write-LauncherIni $tmp @{ mode = '7' }
        $iniBytes = [IO.File]::ReadAllBytes((Join-Path $tmp 'launcher.ini'))
        & $check ((Read-LauncherIni $tmp)['mode'] -eq '7' -and $iniBytes[0] -ne 0xEF) 'launcher.ini keeps the mode (no byte-order mark)'
        $fake = Join-Path $tmp 'Fake Game [Repack]'; New-Item -ItemType Directory -Force $fake | Out-Null
        & $check (-not (Test-GameDir $fake)) 'an empty folder is not a game folder'
        foreach ($f in 'game_scarlett_master.exe', 'shaders.rpf') { [IO.File]::WriteAllText((Join-Path $fake $f), '') }
        $saved = Save-GameDir $tmp $fake
        $gd = [IO.File]::ReadAllBytes((Join-Path $tmp 'game_dir.txt'))
        & $check ($saved -eq $fake -and [Text.Encoding]::UTF8.GetString($gd) -ceq $fake -and $gd[0] -ne 0xEF) 'Browse saves game_dir.txt as play-gta6-framegen.ps1 does (the path, UTF-8, no BOM)'
        # (Gone before the real readings: the drive search would find it, as PowerShell 7 has a Temp: drive.)
        Remove-Item -LiteralPath $fake -Recurse -Force
    } finally {
        if ($script:SettingsDir -eq $tmp) { $script:SettingsDir = $realDir }
    }

    # The real readings into the panels.
    Initialize-Window
    $done = Wait-Background 180
    & $check ($done -and $null -ne $script:Readings) "This PC read in the background (status bar: $($ui.StatusText.Text))"
    foreach ($r in $SysRows) {
        $v = $ui["Val$($r.Id)"].Text; $s = $ui["Sub$($r.Id)"].Text
        & $check ($v -and $v -ne 'reading...') ("{0,-24} {1}{2}" -f $r.Label, $v, $(if ($s) { "  ($s)" }))
    }
    & $check ($ui.VersionText.Text -and $ui.VersionText.Text -ne 'reading version...') "version: $($ui.VersionText.Text)"
    & $check ($script:Recommended -eq '3' -and $ui.RecTitle.Text -ne 'Reading this PC...') "recommended: $($ui.RecTitle.Text) -- $($ui.RecWhy.Text)"
    & $check ($ModeIds -contains $script:Mode -and $ui["Mode$($script:Mode)"].IsChecked) "mode card selected: $($script:Mode)"
    & $check ($null -ne $script:ShaderStatus -and $ui.ShaderTitle.Text -ne 'Checking shader cache...') "shader cache status: $($ui.ShaderPillText.Text) -- $($ui.ShaderTitle.Text)"
    foreach ($l in @($ui.CheckList.ItemsSource | Where-Object { $_ })) { Write-Host "     check: $l" }

    if (-not $NoReport) {
        Start-Report -NoSave
        $done = Wait-Background 260
        & $check ($done -and $ui.RepText.Text.Trim().Length -gt 0) "report made by scripts\report.ps1 ($(@($ui.RepText.Text -split "`r?`n").Count) lines; -NoSave: no file, no clipboard; $($ui.RepStatus.Text))"
    }

    if ($Preview) {
        try {
            $w = [double]1200; $h = [double]800
            if ($PreviewSize -match '^(\d+)x(\d+)$') { $w = [double]$Matches[1]; $h = [double]$Matches[2] }
            $root = $window.Content
            $window.Content = $null
            $ui["Nav$PreviewPage"].IsChecked = $true
            Update-Layout ($w - 210 - 2)
            $root.Measure((New-Object Windows.Size($w, $h)))
            $root.Arrange((New-Object Windows.Rect(0, 0, $w, $h)))
            $root.UpdateLayout()
            $scale = 1.5
            $dpi = 96 * $scale
            $bmp = [Windows.Media.Imaging.RenderTargetBitmap]::new([int]($w * $scale), [int]($h * $scale), $dpi, $dpi, [Windows.Media.PixelFormats]::Pbgra32)
            $bmp.Render($root)
            $enc = New-Object Windows.Media.Imaging.PngBitmapEncoder
            $enc.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bmp))
            $fs = [IO.File]::Create($Preview)
            try { $enc.Save($fs) } finally { $fs.Dispose() }
            & $check ((Get-Item -LiteralPath $Preview).Length -gt 10000) "preview rendered off-screen: $Preview"
        } catch { & $check $false "preview: $($_.Exception.Message)" }
    }
    try { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue } catch { }
    if ($fails.Count) { Write-Host "self-test: $($fails.Count) FAILED"; exit 1 }
    Write-Host 'self-test: ok'
    exit 0
}

if ($SelfTest) { Invoke-SelfTest }

$ErrorActionPreference = 'Continue'
# Something unexpected in a button: said in the status bar, the window stays.
$window.Dispatcher.Add_UnhandledException({ param($s, $e) $e.Handled = $true; Set-Status "Something went wrong: $($e.Exception.Message)" })
$window.Add_ContentRendered({ Update-Layout; [void]$ui.PlayBtn.Focus() })
if ($CloseAfter -gt 0) {
    $window.WindowStartupLocation = 'Manual'; $window.Left = -30000; $window.Top = -30000
    $window.ShowActivated = $false; $window.ShowInTaskbar = $false
    $closer = New-Object Windows.Threading.DispatcherTimer
    $closer.Interval = [TimeSpan]::FromSeconds($CloseAfter)
    $closer.Add_Tick({ $closer.Stop(); $window.Close() })
    $closer.Start()
}
Initialize-Window
try { [void]$window.ShowDialog() }
catch { Show-Fatal "The launcher window stopped: $($_.Exception.Message)`r`nPLAY_FRAMEGEN.cmd still works." }
foreach ($j in @($script:Jobs)) { try { $j.Ps.Stop(); $j.Ps.Dispose(); $j.Rs.Dispose() } catch { } }
if ($CloseAfter -gt 0) {
    Write-Host "status: $($ui.StatusText.Text)"
    foreach ($r in $SysRows) { Write-Host ("{0,-24} {1}" -f $r.Label, $ui["Val$($r.Id)"].Text) }
    Write-Host "mode: $($script:Mode); recommended: $($script:Recommended); version: $($ui.VersionText.Text)"
    if (-not $script:Readings) { exit 1 }
}
exit 0
