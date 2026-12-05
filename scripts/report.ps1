# Xiaohu run report: REPORT.cmd, Xiaohu-Launcher.cmd and PLAY_FRAMEGEN.cmd report show this report, save victory-report.txt and copy it to the clipboard.
# Both launchers enable VICTORY_REPORT_DETAILS=1 unless explicitly set. Up to 30 extra lines for an unfinished
# start or a failed run: startup progress, current SDK files, Application crash records and the final log lines.
#
# What it reads: the newest run log (VICTORY_LOG_FILE, else the newest *.log in %LOCALAPPDATA%\victory\logs or in
# VICTORY_HOME\logs), this PC's readings (scripts\launch-checks.ps1's), and Windows' System event log for graphics
# driver errors (nvlddmkm), a driver that stopped responding (Display 4101) and unclean restarts (Kernel-Power 41,
# EventLog 6008) from the run's start to 30 minutes after its end, or to the next run's log if that came sooner.
#
# Privacy: no user name, no computer name, no e-mail address, no full path (the profile folder shows as
# %USERPROFILE%, the game's folder as its drive and <game folder>, any other path as its drive and <path>), and
# nothing from the game's own files. Every line goes through Protect-Text last. -SelfTest checks that.
#
# It never stops anything: every reading is in try/catch, and a reading that fails leaves its line out.
#
#   scripts\report.ps1                   the newest run's log
#   scripts\report.ps1 -Log <file>       that log
#   scripts\report.ps1 -SelfTest         the privacy check (exit 0 when it holds)
param(
    [string]$Log = '',
    [string]$GameDir = '',
    # Driver errors this many minutes after the log's last line still count (a stall ends the log before Windows
    # writes its error).
    [int]$AfterMinutes = 30,
    # Not written to victory-report.txt and not put on the clipboard (tests).
    [switch]$NoSave,
    [switch]$SelfTest
)
$ErrorActionPreference = 'Continue'
$repo = Split-Path $PSScriptRoot -Parent
$inv = [Globalization.CultureInfo]::InvariantCulture
# More names to take out (the self-test's made-up owner).
$script:ExtraNames = @()
$untaggedImage = '^victory-image-[0-9a-f]{16}\.dll$'
$details = $env:VICTORY_REPORT_DETAILS -eq '1' -or $SelfTest

# ---- Privacy -------------------------------------------------------------------------------------------------

# What must not show, from this PC: the names (user, computer, domain, the owner Windows was registered to) and the
# folders (profile, the game's, the launcher's). $Extra: more names (tests).
function New-PrivacyContext([string[]]$GameDirs, [string[]]$Extra = @()) {
    $names = New-Object System.Collections.Generic.List[string]
    $add = { param($n) $n = "$n".Trim(); if ($n.Length -ge 2 -and -not $names.Contains($n)) { $names.Add($n) } }
    foreach ($n in @($env:USERNAME, $env:COMPUTERNAME, $env:USERDOMAIN, $env:LOGONSERVER -replace '^\\+', '')) { & $add $n }
    try { & $add ([Environment]::UserName); & $add ([Environment]::MachineName) } catch { }
    try {
        $cv = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' -ErrorAction Stop
        foreach ($n in @($cv.RegisteredOwner, $cv.RegisteredOrganization)) {
            if ("$n" -and "$n" -notmatch '^(user|owner|windows user|microsoft)$') { & $add $n }
        }
    }
    catch { }
    try { if ($env:USERPROFILE) { & $add (Split-Path $env:USERPROFILE -Leaf) } } catch { }
    # The account's full name (a real name), whole and each word of 4 letters or more.
    try {
        $u = "$env:USERNAME" -replace "'", "''"
        $acct = Get-CimInstance Win32_UserAccount -Filter "Name='$u' AND LocalAccount=True" -OperationTimeoutSec 3 -ErrorAction Stop | Select-Object -First 1
        if ($acct -and "$($acct.FullName)".Trim()) {
            & $add $acct.FullName
            foreach ($w in ("$($acct.FullName)" -split '\s+')) { if ($w.Length -ge 4) { & $add $w } }
        }
    }
    catch { }
    foreach ($n in $Extra) { & $add $n }
    # Folders, the longest first (a folder inside another is replaced before it).
    $folders = New-Object System.Collections.Generic.List[object]
    $addDir = { param($p, $as) $p = "$p".Trim().Trim('"').TrimEnd('\'); if ($p.Length -ge 3) { $folders.Add([pscustomobject]@{ Path = $p; As = $as }) } }
    foreach ($g in $GameDirs) {
        try {
            if ("$g".Trim()) { $full = [IO.Path]::GetFullPath("$g".Trim().Trim('"')); & $addDir $full ("$([IO.Path]::GetPathRoot($full))".TrimEnd('\') + '\<game folder>') }
        }
        catch { }
    }
    & $addDir $repo '<launcher folder>'
    & $addDir $env:LOCALAPPDATA '%LOCALAPPDATA%'
    & $addDir $env:APPDATA '%APPDATA%'
    & $addDir $env:TEMP '%TEMP%'
    & $addDir $env:USERPROFILE '%USERPROFILE%'
    $sorted = @($folders | Sort-Object { $_.Path.Length } -Descending)
    return @{ Names = @($names | Sort-Object Length -Descending); Folders = $sorted }
}

# One line with the private parts taken out (see the top). Never throws: a line it cannot clean is dropped.
function Protect-Text([string]$Text, $Ctx) {
    try {
        $t = "$Text"
        # Scrub exception detail separately so a path cannot consume its closing bracket.
        if ($t.StartsWith('Layer:') -and $t -match '^(Layer: +0x[\da-f]{8} at .+?) ([(\[])(.*)([)\]])$') {
            $prefix = $Matches[1]; $open = $Matches[2]; $inside = $Matches[3]; $close = $Matches[4]
            $inside = Protect-Text $inside $Ctx
            if (($inside -replace '(?:\\+|/)<(?:path|game folder)>', '') -match '[\\/]') { $inside = '<path in detail>' }
            $t = "$prefix $open$inside$close"
        }
        # Known folders, written with either slash (and Rust's doubled backslashes).
        foreach ($f in $Ctx.Folders) {
            $pat = [regex]::Escape($f.Path) -replace '\\\\', '(?:\\{1,2}|/)'
            # (Not before a space: "My Copy (v1) Backup" is another folder, taken out below as a path.)
            $t = [regex]::Replace($t, $pat + '(?=$|[\\/''"),;:])', $f.As.Replace('$', '$$'), 'IgnoreCase')
        }
        # Nothing of what is in the game's folder (its files' names), nor of any other path: quoted paths whole,
        # then an unquoted one from its start to the end of the line or to the first ": " (a colon cannot be in a
        # file name; folder names hold spaces). The drive or variable stays.
        # (A closing quote is one not followed by a letter or another quote: "Sam's Saves" stays inside.)
        $t = [regex]::Replace($t, "(['""])([A-Za-z]:\\<game folder>)[\\/][^'""]*\1(?![\w'""])", '$1$2\<path>$1')
        $t = [regex]::Replace($t, "(<game folder>)[\\/](?!<)(?:(?!: ).)*", '$1\<path>')
        $t = [regex]::Replace($t, "(['""])((?:[A-Za-z]:|%[A-Za-z_]+%)[\\/]|\\\\|//)(?!<)[^'""]+\1(?![\w'""])", '$1$2<path>$1')
        $t = [regex]::Replace($t, "(?<![A-Za-z])([A-Za-z]:|%[A-Za-z_]+%)[\\/](?!<)(?:(?!: ).)*", '$1\<path>')
        $t = [regex]::Replace($t, "(?<![\w:\\/])(?:\\\\|//)(?!<)(?:(?!: ).)*", '\\<path>')
        # Paths without a drive: \Device\..., \Users\..., .\ and ..\ (two levels at least, so a lone \n stays).
        $t = [regex]::Replace($t, "(?<![\w<>%:\\/.])(?:\.{1,2}\\|\\(?=[^\s\\'""<>|:]+\\))(?![<\\])(?:(?!: ).)*", '\<path>')
        # A launcher-relative tail or a POSIX path must not expose its remaining folders.
        $t = [regex]::Replace($t, '(<launcher folder>)[\\/](?:(?!: ).)*', '$1\<path>')
        if ($t.StartsWith('Layer:')) {
            $t = $t -replace '[\x00-\x1f\x7f-\x9f\u2028\u2029]', ' '
            if (($t -replace '(?:\\+|/)<(?:path|game folder)>', '') -match '[\\/]') {
                $t = $t -replace '(VIctory: host GPU failure).*', '$1: <path in message>'
            }
            if ($t.Length -gt 300 -and $t -like 'Layer:*VIctory: host GPU failure*') { $t = $t.Substring(0,297) + '...' }
        }
        if ($t.StartsWith('Tail: ')) {
            $t = $t -replace '[\x00-\x1f\x7f-\x9f\u2028\u2029]', ' '
            # A relative path may start with a private folder containing spaces. Its beginning is ambiguous.
            # Keep the timestamp/target and redact the message if any path delimiters survived the known patterns.
            $probe = $t -replace '(?:\\+|/)<(?:path|game folder)>', '' -replace '\b(draws|ms|bytes)/frame\b', ''
            if ($probe -match '[\\/]') {
                $prefix = if ($t -match '^(Tail: \S+Z\s+(?:INFO|WARN|ERROR|DEBUG|TRACE)\s+[\w:]+: )') { $Matches[1] } else { 'Tail: ' }
                $t = $prefix + '<path in message>'
            }
        }
        $t = [regex]::Replace($t, '(?i)/(?:Users|home)/[^/\s]+', '/<user>')
        $t = [regex]::Replace($t, '[\w.+-]+@[\w-]+(?:\.[\w-]+)+', '<e-mail>')
        foreach ($n in $Ctx.Names) {
            $as = if ($n -eq $env:COMPUTERNAME -or $n -eq [Environment]::MachineName) { '<computer>' } else { '<user>' }
            if ($n.Length -ge 3) { $t = [regex]::Replace($t, [regex]::Escape($n), $as, 'IgnoreCase') }
            else { $t = [regex]::Replace($t, '(?<![A-Za-z0-9])' + [regex]::Escape($n) + '(?![A-Za-z0-9])', $as, 'IgnoreCase') }
        }
        return $t
    }
    catch { return $null }
}

# ---- The run's log -------------------------------------------------------------------------------------------

# The newest run log, '' where none.
function Find-RunLog {
    $c = @()
    try { if ($env:VICTORY_LOG_FILE -and (Test-Path -LiteralPath $env:VICTORY_LOG_FILE -PathType Leaf)) { $c += Get-Item -LiteralPath $env:VICTORY_LOG_FILE } } catch { }
    foreach ($d in @($(if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA 'victory\logs' }), $(if ($env:VICTORY_HOME) { Join-Path $env:VICTORY_HOME 'logs' }))) {
        try { if ($d -and (Test-Path -LiteralPath $d)) { $c += @(Get-ChildItem -LiteralPath $d -Filter *.log -File -ErrorAction SilentlyContinue) } } catch { }
    }
    $newest = $c | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($newest) { return $newest.FullName }
    return ''
}

function Get-Median([double[]]$v) {
    if ($null -eq $v -or $v.Count -eq 0) { return $null }
    $s = @($v | Sort-Object); $n = $s.Count
    if ($n % 2) { return $s[[int](($n - 1) / 2)] }
    return ($s[$n / 2 - 1] + $s[$n / 2]) / 2
}

function Read-LayerNote([string]$Line, $At) {
    $note = @{ At = $At; Frames = @(); Code = ''; Module = ''; ForeignImage = $false; Summary = '' }
    if ($Line.StartsWith('VIctory: host GPU failure')) {
        $note.Summary = $Line
        $note.ForeignImage = $Line -match '(?<![\w.-])victory-image-[0-9a-f]{16}\.dll(?![\w.-])'
        return $note
    }
    # locate() reports a bare address when Windows cannot resolve a module.
    if ($Line -match '^VIctory: unhandled exception (0x[\da-f]{8}) at (?:(.+?)\+(0x[\da-f]+)|(0x[\da-f]+))(?: (\(.*\)|\[.*\]))?$') {
        $note.Code = $Matches[1]; $detail = $Matches[5]
        $location = if ($Matches[2]) {
            $note.Module = ($Matches[2] -split '[\\/]')[-1]
            $note.Offset = $Matches[3]
            $note.Module + '+' + $note.Offset
        } else { $Matches[4] }
        $note.Summary = "$($note.Code) at $location"
        if ($detail) { $note.Summary += " $detail" }
    } else { $note.Summary = 'unhandled exception (location unavailable)' }
    return $note
}

function Add-LayerFrame($Note, [string]$Line) {
    if ($Note.Code -and $Line -match '^\s+#(\d+)\s+(.+?)\+(0x[\da-f]+)\s*$') {
        $index = $Matches[1]; $leaf = ($Matches[2] -split '[\\/]')[-1]; $offset = $Matches[3]
        if ($leaf -match $untaggedImage) { $Note.ForeignImage = $true }
        if ($index -match '^[0-7]$' -and $Note.Frames.Count -lt 8) { $Note.Frames += $leaf + '+' + $offset }
    }
}

# Each timestamp introduces exactly one entry, including panics which this report does not use.
function Find-LayerNote($From, $To, [string]$Path) {
    if (-not $From -or -not $To) { return }
    try {
        if (-not $Path) {
            $root = if ($env:VICTORY_HOME) { $env:VICTORY_HOME } else { Join-Path $env:LOCALAPPDATA 'victory' }
            $Path = Join-Path $root 'data\7952987A\crashes.log'
        }
        $start = $From.ToUniversalTime(); $end = $To.ToUniversalTime().AddMinutes(2)
        $at = $null; $entry = $null; $last = $null
        foreach ($line in [IO.File]::ReadLines($Path)) {
            if ($line.StartsWith('unix time ')) {
                $entry = $null; $at = $null
                if ($line -match '^unix time (\d{1,11}), process \d+$') {
                    $stamp = [DateTimeOffset]::FromUnixTimeSeconds([long]$Matches[1]).UtcDateTime
                    if ($stamp -ge $start -and $stamp -le $end) { $at = $stamp }
                }
            } elseif ($at) {
                if ($line -match '^VIctory: (unhandled exception|host GPU failure)') {
                    $entry = Read-LayerNote $line $at; $last = $entry
                }
                $at = $null
            } elseif ($entry -and $line.StartsWith('  #')) { Add-LayerFrame $entry $line }
            elseif ($line -notmatch '^  (rax |r8 )') { $entry = $null }
        }
        return $last
    } catch { return }
}

function Format-HitchCause([string]$Msg, [double]$WallMs) {
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $get = { param($pat) if ($Msg -match $pat) { [double]::Parse($Matches[1], $inv) } else { 0.0 } }
    $parts = New-Object System.Collections.Generic.List[object]
    $add = { param($v, $label) if ($v -ge 5.0) { $parts.Add([pscustomobject]@{ V = $v; Text = $label }) } }

    $titleWait = & $get '\btitle_wait ([\d.]+)'
    $waitLists = & $get '\bwaiting_for_lists ([\d.]+)'
    $queueWait = & $get '\bqueue_wait ([\d.]+)'
    $prep = & $get '\bpreparing ([\d.]+) ms'
    $copies = & $get '\bcopies ([\d.]+)'
    $textures = & $get '\btextures ([\d.]+)'
    $refresh = & $get '\brefresh ([\d.]+)'
    $listsSteps = & $get '\blists_steps ([\d.]+)'
    $remap = & $get '\bremap settles ([\d.]+)'
    $cardWait = & $get '\bcard waits ([\d.]+)'
    $landing = & $get '\brelay landing ([\d.]+)'
    $present = & $get '\bpresent ([\d.]+)'
    $dxgi = & $get '\bdxgi ([\d.]+)'
    $sl = & $get '\bstreamline ([\d.]+)'
    $pipeWait = & $get 'pipeline waits ([\d.]+) ms'
    $resident = & $get '\bMakeResident ([\d.]+) ms'

    & $add $titleWait "title_wait $([int][math]::Round($titleWait))"
    & $add $resident "MakeResident $([int][math]::Round($resident))"
    & $add $pipeWait "pipeline_wait $([int][math]::Round($pipeWait))"
    if ($prep -ge 5.0) {
        $sub = @()
        if ($listsSteps -ge 5.0) { $sub += "lists_steps $([int][math]::Round($listsSteps))" }
        if ($copies -ge 5.0) { $sub += "copies $([int][math]::Round($copies))" }
        if ($textures -ge 5.0) { $sub += "tex $([int][math]::Round($textures))" }
        if ($refresh -ge 5.0 -and $sub.Count -lt 2) { $sub += "refresh $([int][math]::Round($refresh))" }
        $s = "prep $([int][math]::Round($prep))" + $(if ($sub.Count) { "[$($sub -join ',')]" } else { '' })
        & $add $prep $s
    }
    & $add $waitLists "wait_lists $([int][math]::Round($waitLists))"
    & $add $queueWait "queue_wait $([int][math]::Round($queueWait))"
    & $add $cardWait "card_wait $([int][math]::Round($cardWait))"
    & $add $remap "remap $([int][math]::Round($remap))"
    & $add $landing "landing $([int][math]::Round($landing))"
    if ($present -ge 5.0) {
        $psub = @()
        if ($dxgi -ge 5.0) { $psub += "dxgi $([int][math]::Round($dxgi))" }
        if ($sl -ge 5.0) { $psub += "sl $([int][math]::Round($sl))" }
        & $add $present ("present $([int][math]::Round($present))" + $(if ($psub.Count) { "[$($psub -join ',')]" } else { '' }))
    }

    $top = @($parts | Sort-Object V -Descending | Select-Object -First 3 | ForEach-Object { $_.Text })
    $attributed = $titleWait + $prep + $waitLists + $queueWait + $cardWait + $remap + $landing + $present + $pipeWait + $resident
    if ($WallMs -gt 100.0 -and $attributed -lt ($WallMs * 0.5)) {
        $top += "unattributed ~$([int][math]::Round($WallMs - $attributed))"
    }
    if ($Msg -match '\bavail_ram (\d+) MB' -and [int]$Matches[1] -lt 1024) { $top += "avail_ram $($Matches[1])MB" }
    if ($Msg -match '\bpage_faults \+(\d+)' -and [int]$Matches[1] -ge 500) { $top += "pf+$($Matches[1])" }
    if ($Msg -match '\bbg_steal ([\d.]+)' -and [double]::Parse($Matches[1], $inv) -ge 2.0) { $top += "bg_steal $($Matches[1])c" }
    if ($Msg -match '\bforeground false\b') { $top += 'unfocused' }
    if (-not $top.Count) { return "$([int][math]::Round($WallMs)) ms" }
    return "$([int][math]::Round($WallMs)) ms ($($top -join ', '))"
}

# Top-level VICTORY_*=value switches from a run log's header line, ignoring quoted --set/-More arguments inside
# VICTORY_MENU_ARGS=... so e.g. --set 'VICTORY_DLSS=1' never overwrites VICTORY_DLSS=1 with "1'".
function Get-HeaderSwitches([string]$Header) {
    $sw = [ordered]@{}
    if (-not $Header) { return $sw }
    $body = if ($Header -match ' switches:\s*(.*)$') { $Matches[1] } else { $Header }
    $unquoted = [regex]::Replace($body, "'(?:[^']|'')*'|""(?:[^""\\]|\\.)*""", ' ')
    foreach ($m in [regex]::Matches($unquoted, '(?:^|\s)(VICTORY_[A-Z0-9_]+)=(\S*)')) {
        $k = $m.Groups[1].Value
        if (-not $sw.Contains($k)) { $sw[$k] = $m.Groups[2].Value }
    }
    return $sw
}

# Unredacted value of a path switch in a run log's header (handles spaces in paths up to the next VICTORY_*=).
# Used only internally to check file existence or build privacy contexts; never emitted directly.
function Get-HeaderPathValue([string]$Header, [string]$Key) {
    if (-not $Header -or -not $Key) { return '' }
    if ($Header -match (' switches:.*?(?:^|\s)' + [regex]::Escape($Key) + '=(.+?)(?=\s+VICTORY_[A-Z0-9_]+=|$)')) {
        return $Matches[1].Trim()
    }
    return ''
}

# Extracts the title executable path from either play-foxhound.ps1 (-Exe '...') or victory play (VICTORY_MENU_ARGS=play '...').
function Get-HeaderExePath([string]$Header) {
    if (-not $Header) { return '' }
    if ($Header -match "-Exe '((?:[^']|'')+)'") { return ($Matches[1] -replace "''", "'") }
    if ($Header -match "VICTORY_MENU_ARGS=play '((?:[^']|'')+)'") { return ($Matches[1] -replace "''", "'") }
    return ''
}

# The numbers of one run log (the game's lines; texts as crates\victory-gpu writes them).
function Read-RunLog([string]$Path) {
    $r = @{ Header = ''; First = $null; Last = $null; World = $null; Fps = (New-Object Collections.Generic.List[double]); Shown = (New-Object Collections.Generic.List[double]); FgOn = $false; Over50 = 0; Over100 = 0; Over33 = 0; Micro33To50 = 0; HasHealth = $false
        MedianMs = (New-Object Collections.Generic.List[double]); P95Ms = (New-Object Collections.Generic.List[double]); P99Ms = (New-Object Collections.Generic.List[double])
        Longest = 0.0; Budget = 0; Oom = 0; Dropped = (New-Object Collections.Generic.List[double]); DroppedIndirect = (New-Object Collections.Generic.List[double]); Errors = 0; FirstErrors = @(); Warnings = 0; UniqueWarnings = 0; LastWarnings = @(); Stall = 0; NoProgress = 0
        Adapter = ''; Driver = ''; ExeArg = ''; Lines = 0; InfoLines = 0; WarnLines = 0; LogLevelHint = ''; HeaderAdapter = ''; TextureNoRoom = 0
        Stage = 0; HostCard = ''; Model = ''; Rejected = $false; Closed = $false
        Making = (New-Object Collections.Generic.List[object]); PipelineDiag = @(); PipelineWarnings = [ordered]@{}; Library = ''
        Layer = $null; Tail = (New-Object 'Collections.Generic.Queue[string]'); Reasons = @(); ExitCode = $null
        # Startup / config
        BuildRev = ''; BuildProfile = ''; StartupConsole = ''; StartupDlssMode = ''; StartupDlssAvail = $null; StartupFgSummary = ''
        StartupDriver = ''; StartupVramMB = 0; StartupDxgiBudgetMB = 0; StartupRamTotalMB = 0; StartupRamAvailMB = 0; StartupCommitMB = 0
        ShaderKey = ''; EffectiveSwitches = ''; StreamBound = ''; HwRtSwitch = ''; RtSwitches = @()
        # Hitches & CPU saturation
        WorldHitches = (New-Object Collections.Generic.List[object]); AllHitches = (New-Object Collections.Generic.List[object])
        MinIdleCores = $null; TotalCores = 0.0; MaxBgSteal = 0.0; LowIdleSecs = 0; CpuSecs = 0
        # FrameGen & Reflex
        FgRequested = ''; FgChosen = ''; FgReason = ''; FgStatusLast = ''; FgFallback1x = (New-Object Collections.Generic.List[string])
        ReflexActive = $null; PclActive = $null; ReflexCode = ''; FgDropsCount = 0; FgDropsTotal = 0; FgUntaggedTotal = 0
        FsrOn = 0; FsrOff = 0; FsrFailed = 0; FsrNote = ''; VfgNote = ''; VfgGenerated = $false
        # Memory / windows / MakeResident / caches
        RamWsPeak = 0; RamWsLast = 0; RamPrivLast = 0; AvailRamMin = [int64]::MaxValue; AvailRamLast = 0
        PageFaultsTotal = [int64]0; PageFaultsPeakDelta = [int64]0
        VramPeakMB = 0; VramBudgetMB = 0
        UnsizedWinPeak = 0; UnsizedWinPeakMB = 0; UnsizedWinLast = 0; UnsizedWinLastMB = 0; HasUnsized = $false
        MakeResidentCount = 0; MakeResidentMs = 0.0; MakeResidentMaxMs = 0.0
        ShadersWarm = 0; ShadersCold = 0; HasShaderCounts = $false
        PipesLib = 0; PipesMade = 0; PipeLibStatus = ''; HasPipeCounts = $false
        # Ray tracing (DXR)
        RtSeen = $false; RtInit = ''; RtBlasLive = 0; RtBlasMB = 0; RtBlasBudgetMB = 0; RtTlasLive = 0
        RtEvicted = 0; RtEvictedMB = 0; RtRefitDeferred = 0; RtBuildDeferred = 0; RtBacklogFrames = 0; RtWaitingNow = 0
        # Device removed / DRED
        DeviceRemoved = ''; DredState = ''; DredFault = ''; DredBreadcrumb = ''; LastSubmission = '' }
    $stampRe = [regex]'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z\s+([A-Z]+)\s+(\S+?):\s(.*)$'
    $ansi = [regex]'\x1b\[[0-9;]*m'
    # host.rs, the 5-second line: "<fps> fps, ..., <draws> draws/frame, dropped <n> without a host pipeline (<m> being
    # made) and <k> indirect" (the drops are per frame).
    $fpsRe = [regex]' fps, .*?, (\d+) draws/frame, dropped ([\d.]+) without a host pipeline \((\d+) being made\) and ([\d.]+) indirect'
    # frame_times.rs, every second.
    $ftRe = [regex]'frame times: (\d+) frames, median ([\d.]+) ms, p95 ([\d.]+), p99 ([\d.]+), longest ([\d.]+)(?:; (\d+) over 50 ms(?:, (\d+) over 100 ms)?)?'
    # streamline.rs: frames shown by frame generation (its own and the rendered ones it presents).
    $fgRe = [regex]'DLSS Frame Generation: (\d+) presents with it on, (\d+) off, (\d+) frames shown by it(?: \(status (0x[0-9a-fA-F]+)(?:, drops_total=(\d+), untagged=(\d+), reflex=(true|false), pcl=(true|false))?\))?'
    $cpuRe = [regex]'^CPU over ([\d.]+) s wall: process ([\d.]+) CPU-s, system idle ([\d.]+)/([\d.]+) CPU-s'
    $lfRe = [regex]'^long frame ([\d.]+) ms:'
    $unsizedRe = [regex]'windows of title memory outside buffers: \d+ alive \d+ MB .*?of them (\d+) asked for without a length .*? (\d+) MB'
    $resRe = [regex]'^new memory waited for .*?since the start: (\d+) times, ([\d.]+) ms, the longest ([\d.]+) ms'
    $roomRe = [regex]'the texture queue''s room: (\d+) MB in use .*?budget of (\d+) MB'
    $inBlock = $false; $lastFt = $null; $lastFg = $null; $past = $false
    $budgetSeconds = New-Object 'System.Collections.Generic.HashSet[string]'
    $keptSeconds = New-Object 'System.Collections.Generic.HashSet[string]'
    $errorKinds = [ordered]@{}
    $warnKinds = [ordered]@{}
    $warnSeq = 0
    $parse = { param($s) [datetime]::Parse($s, $inv, [Globalization.DateTimeStyles]'AdjustToUniversal,AssumeUniversal') }
    # (Shared for writing: the log of a run still going, or of a launcher window still open, can be read.)
    $reader = New-Object IO.StreamReader((New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]'ReadWrite, Delete')), [Text.Encoding]::UTF8)
    try {
    while ($null -ne ($raw = $reader.ReadLine())) {
        $r.Lines++
        # Fast-skip ultra-high-volume per-frame profiler dumps (can be >60k lines / 70 MB in bench logs).
        if ($raw.IndexOf('victory_gpu::cpu_counts::wall:') -ge 0 -or $raw.IndexOf('victory_gpu::frame_trace:') -ge 0) { continue }
        $l = if ($raw.IndexOf([char]27) -ge 0) { $ansi.Replace($raw, '') } else { $raw }
        if ($details) {
            if ($l -match '^# victory exit code: (-?\d+)$') { $r.ExitCode = $Matches[1]; continue }
            if ($l.StartsWith('VIctory: unhandled exception') -or $l.StartsWith('VIctory: host GPU failure')) {
                $r.Layer = Read-LayerNote $l $r.Last
                $inBlock = $true
                continue
            }
            if ($inBlock) {
                if ($l.StartsWith('  #')) { Add-LayerFrame $r.Layer $l; continue }
                # Title output can span lines. Resume only when the regular logger or launcher writes again.
                if (-not $stampRe.IsMatch($l) -and -not $l.StartsWith('# ')) { continue }
                $inBlock = $false
            }
            if ($r.Tail.Count -eq 12) { $null = $r.Tail.Dequeue() }
            $r.Tail.Enqueue($l)
            if ($l.StartsWith('#')) {
                $r.Stage = [math]::Max(1, $r.Stage)
                if ($l -match '^# (?:launcher: (.+)|check: (The card has .+))$' -and $r.Reasons.Count -lt 4) {
                    $r.Reasons += ($Matches[1] + $Matches[2])
                }
            }
            if ($r.Stage -lt 4 -and $l -match 'highest shader model here 0x([0-9])([0-9]); such a root signature was') {
                $r.Model = "$($Matches[1]).$($Matches[2])"; $r.Rejected = $true
                $r.Stage = [math]::Max(3, $r.Stage)
            }
        }
        if ($r.Lines -le 3 -and $l.StartsWith('# console=')) {
            $r.Header = $l
            if ($l -match '\bVICTORY_STREAM_BOUND=(\S+)') { $r.StreamBound = $Matches[1] }
            if ($l -match '\bVICTORY_HW_RT=(\S+)') { $r.HwRtSwitch = $Matches[1] }
            foreach ($rm in [regex]::Matches($l, '\b(VICTORY_HW_RT[A-Z0-9_]*)=([A-Za-z0-9_.,+-]+)')) {
                $pair = "$($rm.Groups[1].Value)=$($rm.Groups[2].Value)"
                if ($r.RtSwitches -notcontains $pair) { $r.RtSwitches += $pair }
            }
            continue
        }
        # Past the budget: Streamline's own calls (with the one-time warning) and our once-a-second summary tell of the
        # same seconds, the summary about a second later; each kind's seconds are counted apart and the larger told
        # (their union would count the edges twice). Counted below, once the line's time is read.
        $past = 0
        if ($l.IndexOf('Exceeded VRAM budget') -ge 0 -or $l.IndexOf('past its budget') -ge 0) { $past = 1 }
        elseif ($l.IndexOf("past the card's memory budget") -ge 0) { $past = 2 }
        if ($l.IndexOf('8007000E', [StringComparison]::OrdinalIgnoreCase) -ge 0 -and $l.IndexOf('pipeline', [StringComparison]::OrdinalIgnoreCase) -ge 0) { $r.Oom++ }
        # host\stall.rs's evidence, and host.rs's fence guard ("<who>: host fence at N, target M: no progress for S s").
        if ($l.IndexOf('card stall evidence:') -ge 0) { $r.Stall++ }
        # (and its warnings while it waits: "host fence: no progress for S s").
        elseif ($l.IndexOf('host fence') -ge 0 -and $l.IndexOf('no progress for ') -ge 0) { $r.NoProgress++ }
        if ($l.Length -lt 28 -or $l[4] -ne '-' -or $l[10] -ne 'T') { continue }
        $m = $stampRe.Match($l)
        if (-not $m.Success) { continue }
        $at = & $parse $m.Groups[1].Value
        if (-not $r.First) { $r.First = $at }
        $r.Last = $at
        if ($past -eq 1) { $null = $budgetSeconds.Add($m.Groups[1].Value.Substring(0, 19)) }
        elseif ($past -eq 2) { $null = $keptSeconds.Add($m.Groups[1].Value.Substring(0, 19)) }
        $level = $m.Groups[2].Value; $target = $m.Groups[3].Value; $msg = $m.Groups[4].Value
        if ($level -eq 'INFO') { $r.InfoLines++ } elseif ($level -eq 'WARN') { $r.WarnLines++ }
        if ($msg.IndexOf('textures picked by index: the card has no room for more') -ge 0) { $r.TextureNoRoom++ }
        if ($details) {
            if ($target -eq 'victory_gpu::host') {
                if ($msg -match '^host device on .* adapter=(.+) own_memory_mb=') {
                    $r.HostCard = $Matches[1]; $r.Stage = [math]::Max(2, $r.Stage)
                } elseif ($msg -eq 'host device on the software adapter (WARP)') {
                    $r.HostCard = 'WARP'; $r.Stage = [math]::Max(2, $r.Stage)
                } elseif ($msg -match '^host shader model model=(\d+\.\d+)') {
                    $r.Model = $Matches[1]; $r.Stage = [math]::Max(3, $r.Stage)
                } elseif ($msg -match '^host shader model below 6\.6:.*\bmodel=(unknown|\d+\.\d+)') {
                    $r.Model = $Matches[1]; $r.Rejected = $true; $r.Stage = [math]::Max(3, $r.Stage)
                } elseif ($msg -eq 'host D3D12 device ready') { $r.Stage = [math]::Max(2, $r.Stage) }
            } elseif ($r.Stage -lt 2 -and $target -eq 'victory_gpu::device' -and $msg.StartsWith('D3D12.X device version=')) { $r.Stage = 2 }
            elseif ($r.Stage -lt 4 -and $target -eq 'victory_gpu::pipeline' -and $msg.StartsWith('shader translated ')) { $r.Stage = 4 }
            elseif ($r.Stage -lt 5 -and $target -eq 'victory_gpu::pipeline::host' -and ($msg.StartsWith('host pipeline shaders=') -or $msg -match '^(?:no host pipeline:|host (?:mesh )?pipeline refused)')) { $r.Stage = 5 }
            elseif ($r.Stage -lt 6 -and $target -eq 'victory_gpu::queue' -and $msg.StartsWith('frame presented ')) { $r.Stage = 6 }
            elseif ($r.Stage -lt 6 -and ($target -in @('victory_gpu::draw','victory_gpu::texture','victory_gpu::streamline') -or ($target -eq 'streamline' -and $msg.IndexOf('slEvaluateFeature') -ge 0))) { $r.Stage = 6 }
            elseif ($target -eq 'victory_hle::modules::lifecycle' -and $msg.StartsWith('window closed: suspending the title')) { $r.Closed = $true }
        }
        if ($target -eq 'victory_gpu::pipeline::library' -and $msg -match '^(?:no host pipeline library|host pipeline library (?:loaded|rejected))') {
            $r.Library = $msg
        }
        if ($details) {
            if ($level -eq 'WARN' -and $target -like 'victory_gpu::*' -and $msg -match '^(no host pipeline:|host (?:mesh )?pipeline refused|a pipeline creation method that is not implemented|shader does not translate)') {
                $r.PipelineWarnings[$Matches[1]] = $msg
            } elseif ($target -eq 'victory_gpu::host' -and $msg -match '^dropped [\d.]+/frame without a host pipeline:') {
                $r.PipelineDiag = @(($r.PipelineDiag + $msg) | Select-Object -Last 3)
            }
        }
        # Device-removed / DRED capture (in any ERROR line).
        if ($level -eq 'ERROR') {
            if (-not $r.DeviceRemoved -and $msg -match 'device removed:\s*([^;]+)') { $r.DeviceRemoved = $Matches[1].Trim() }
            if (-not $r.DredState -and $msg -match 'DRED device state ([^;]+)') { $r.DredState = $Matches[1].Trim() }
            if (-not $r.DredFault -and $msg -match 'page fault at (0x[0-9a-fA-F]+[^;]*)') { $r.DredFault = $Matches[1].Trim() }
            if (-not $r.DredBreadcrumb -and $msg -match 'a list stopped at command ([^;]+)') { $r.DredBreadcrumb = $Matches[1].Trim() }
            if (-not $r.LastSubmission -and $msg -match 'last submission: ([^;]+)') { $r.LastSubmission = $Matches[1].Trim() }
            # Distinct texts (numbers aside) with how often each came; cut to length only after Protect-Text.
            $r.Errors++
            $s = "$target`: $msg"; if ($s.Length -gt 400) { $s = $s.Substring(0, 400) }
            $key = $s -replace '\d+', '#'
            if ($errorKinds.Contains($key)) { $errorKinds[$key].N++ }
            elseif ($errorKinds.Count -lt 5) { $errorKinds[$key] = @{ Text = $s; N = 1 } }
        } elseif ($level -eq 'WARN') {
            $r.Warnings++
            $wMsg = ($msg -replace '^\[[0-9-]+\]\[streamline\]\[(?:warn|error|info)\]\[tid:\d+\]\[[^\]]+\]', '').Trim()
            $s = "$target`: $wMsg"; if ($s.Length -gt 400) { $s = $s.Substring(0, 400) }
            $key = ($s -replace '0x[0-9a-fA-F]+', '0x#') -replace '\d+', '#'
            $warnSeq++
            if ($warnKinds.Contains($key)) { $warnKinds[$key].N++; $warnKinds[$key].Seq = $warnSeq; $warnKinds[$key].Text = $s }
            else { $warnKinds[$key] = @{ Text = $s; N = 1; Seq = $warnSeq } }
        }

        # Startup build & hardware headers.
        if ($target -eq 'victory::startup') {
            if ($msg -match 'git_rev=(\S+)') { $r.BuildRev = $Matches[1].Trim('"') }
            if ($msg -match 'profile=(\S+)') { $r.BuildProfile = $Matches[1].Trim('"') }
            if ($msg -match 'console=(\S+)') { $r.StartupConsole = $Matches[1].Trim('"') }
            if ($msg -match 'dlss_avail=(true|false)') { $r.StartupDlssAvail = ($Matches[1] -eq 'true') }
            if ($msg -match 'dlss_mode=(\S+)') { $r.StartupDlssMode = $Matches[1].Trim('"') }
            if ($msg -match 'fg_dlss=(true|false)\s+fg_fsr=(true|false)\s+fg_vfg=(true|false)') {
                $r.StartupFgSummary = if ($Matches[1] -eq 'true') { 'DLSS-G' } elseif ($Matches[3] -eq 'true') { 'VFG' } elseif ($Matches[2] -eq 'true') { 'FSR 3' } else { 'off' }
            }
            continue
        }
        if ($target -eq 'victory_gpu::startup') {
            if ($msg.StartsWith('startup hardware:')) {
                if (-not $r.Adapter -and $msg -match 'adapter="([^"]+)"') { $r.Adapter = $Matches[1] }
                if (-not $r.HostCard -and $msg -match 'adapter="([^"]+)"') { $r.HostCard = $Matches[1] }
                if ($msg -match 'driver=(\S+)' -and $Matches[1] -ne 'unknown') { $r.StartupDriver = $Matches[1] }
                if ($msg -match 'vram_mb=(\d+)') { $r.StartupVramMB = [int]$Matches[1] }
                if ($msg -match 'dxgi_budget_mb=(\d+)') { $r.StartupDxgiBudgetMB = [int]$Matches[1]; if ($r.VramBudgetMB -eq 0) { $r.VramBudgetMB = [int]$Matches[1] } }
                if ($msg -match 'ram_total_mb=(\d+)') { $r.StartupRamTotalMB = [int]$Matches[1] }
                if ($msg -match 'ram_avail_mb=(\d+)') { $r.StartupRamAvailMB = [int]$Matches[1] }
                if ($msg -match 'commit_limit_mb=(\d+)') { $r.StartupCommitMB = [int]$Matches[1] }
                if ($msg -match 'shader_cache_key=([0-9a-f]{8,16})') { $r.ShaderKey = $Matches[1] }
                if ($msg -match 'pipeline_lib=([a-z_]+)') { $r.PipeLibStatus = $Matches[1] }
            } elseif ($msg.StartsWith('startup switches')) {
                if ($msg -match '\| effective:\s*(.+)$') { $r.EffectiveSwitches = $Matches[1].Trim() }
                if ($msg -match '\bVICTORY_STREAM_BOUND=(\S+)') { $r.StreamBound = $Matches[1] }
                if ($msg -match '\bVICTORY_HW_RT=(\S+)') { $r.HwRtSwitch = $Matches[1] }
                foreach ($rm in [regex]::Matches($msg, '\b(VICTORY_HW_RT[A-Z0-9_]*)=([A-Za-z0-9_.,+-]+)')) {
                    $pair = "$($rm.Groups[1].Value)=$($rm.Groups[2].Value)"
                    if ($r.RtSwitches -notcontains $pair) { $r.RtSwitches += $pair }
                }
            }
            continue
        }
        # Compact 10-second health summary.
        if ($target -eq 'victory_gpu::health' -and $msg.StartsWith('health 10s:')) {
            $r.HasHealth = $true
            if ($r.World -and $msg -match '\(>33ms: (\d+) \[33-50ms: (\d+)\]') {
                $r.Over33 += [int]$Matches[1]
                $r.Micro33To50 += [int]$Matches[2]
            }
            if ($msg -match 'ram_ws=(\d+) MB \(peak (\d+)\) ram_priv=(\d+) MB avail_ram=(\d+) MB \(min (\d+)\)') {
                $r.RamWsLast = [int]$Matches[1]
                $r.RamWsPeak = [math]::Max($r.RamWsPeak, [int]$Matches[2])
                $r.RamPrivLast = [int]$Matches[3]
                $r.AvailRamLast = [int]$Matches[4]
                $r.AvailRamMin = [math]::Min($r.AvailRamMin, [int64]$Matches[5])
            }
            if ($msg -match 'page_faults=\+(\d+) \(total (\d+)\)') {
                $r.PageFaultsPeakDelta = [math]::Max($r.PageFaultsPeakDelta, [int64]$Matches[1])
                $r.PageFaultsTotal = [math]::Max($r.PageFaultsTotal, [int64]$Matches[2])
            }
            if ($msg -match 'vram=(\d+)/(\d+) MB') {
                $r.VramPeakMB = [math]::Max($r.VramPeakMB, [int]$Matches[1])
                if ([int]$Matches[2] -gt 0) { $r.VramBudgetMB = [int]$Matches[2] }
            }
            if ($msg -match 'unsized_win=(\d+) \((\d+) MB\)') {
                $r.HasUnsized = $true
                $r.UnsizedWinLast = [int]$Matches[1]; $r.UnsizedWinLastMB = [int]$Matches[2]
                if ([int]$Matches[2] -gt $r.UnsizedWinPeakMB -or ([int]$Matches[2] -eq $r.UnsizedWinPeakMB -and [int]$Matches[1] -gt $r.UnsizedWinPeak)) {
                    $r.UnsizedWinPeak = [int]$Matches[1]; $r.UnsizedWinPeakMB = [int]$Matches[2]
                }
            }
            if ($msg -match 'MakeResident=(\d+) \(([\d.]+) ms, max ([\d.]+) ms\)') {
                $r.MakeResidentCount = [math]::Max($r.MakeResidentCount, [int]$Matches[1])
                $r.MakeResidentMs = [math]::Max($r.MakeResidentMs, [double]::Parse($Matches[2], $inv))
                $r.MakeResidentMaxMs = [math]::Max($r.MakeResidentMaxMs, [double]::Parse($Matches[3], $inv))
            }
            if ($msg -match 'shaders=(\d+) warm / (\d+) cold') {
                $r.HasShaderCounts = $true; $r.ShadersWarm = [int]$Matches[1]; $r.ShadersCold = [int]$Matches[2]
            }
            if ($msg -match 'pipelines=(\d+) lib / (\d+) made \(([a-z_]+)\)') {
                $r.HasPipeCounts = $true; $r.PipesLib = [int]$Matches[1]; $r.PipesMade = [int]$Matches[2]; $r.PipeLibStatus = $Matches[3]
            }
            if ($msg -match 'fg_drops=(\d+) \(untagged=(\d+)\)') {
                $r.FgDropsTotal = [math]::Max($r.FgDropsTotal, [int]$Matches[1])
                $r.FgUntaggedTotal = [math]::Max($r.FgUntaggedTotal, [int]$Matches[2])
            }
            if ($msg -match 'cpu_idle_min=([\d.]+)/([\d.]+) cores \(bg_steal_max=([\d.]+)\)') {
                $ic = [double]::Parse($Matches[1], $inv); $tc = [double]::Parse($Matches[2], $inv); $bs = [double]::Parse($Matches[3], $inv)
                if ($r.CpuSecs -eq 0) {
                    if ($null -eq $r.MinIdleCores -or $ic -lt $r.MinIdleCores) { $r.MinIdleCores = $ic }
                    if ($tc -gt $r.TotalCores) { $r.TotalCores = $tc }
                    if ($bs -gt $r.MaxBgSteal) { $r.MaxBgSteal = $bs }
                }
            }
            continue
        }
        if ($target -eq 'victory_gpu::frame_times') {
            $f = $ftRe.Match($msg)
            if ($f.Success) {
                if ($details -and [int]$f.Groups[1].Value -gt 0) { $r.Stage = 6 }
                $dt = if ($lastFt) { ($at - $lastFt).TotalSeconds } else { 1.0 }
                $lastFt = $at
                if ($r.World) {
                    $r.Fps.Add([double]$f.Groups[1].Value / $(if ($dt -gt 0.5 -and $dt -lt 2) { $dt } else { 1.0 }))
                    $r.MedianMs.Add([double]::Parse($f.Groups[2].Value, $inv))
                    $r.P95Ms.Add([double]::Parse($f.Groups[3].Value, $inv))
                    $r.P99Ms.Add([double]::Parse($f.Groups[4].Value, $inv))
                    $r.Over50 += [int]("0" + $f.Groups[6].Value)
                    $r.Over100 += [int]("0" + $f.Groups[7].Value)
                    $r.Longest = [math]::Max($r.Longest, [double]::Parse($f.Groups[5].Value, $inv))
                }
            }
            continue
        }
        if ($target -eq 'victory_gpu::host::long_frames') {
            if ($msg.StartsWith('long frame ')) {
                $lm = $lfRe.Match($msg)
                if ($lm.Success) {
                    $msVal = [double]::Parse($lm.Groups[1].Value, $inv)
                    $entry = [pscustomobject]@{ Ms = $msVal; Msg = $msg }
                    $r.AllHitches.Add($entry)
                    if ($r.World) { $r.WorldHitches.Add($entry) }
                }
            } elseif ($msg.StartsWith('CPU over ')) {
                $cm = $cpuRe.Match($msg)
                if ($cm.Success) {
                    $wall = [double]::Parse($cm.Groups[1].Value, $inv)
                    if ($wall -ge 0.2) {
                        $proc = [double]::Parse($cm.Groups[2].Value, $inv)
                        $idle = [double]::Parse($cm.Groups[3].Value, $inv)
                        $sys = [double]::Parse($cm.Groups[4].Value, $inv)
                        $idleCores = $idle / $wall
                        $totCores = $sys / $wall
                        $bgSteal = [math]::Max(0.0, (($sys - $idle) - $proc) / $wall)
                        $r.CpuSecs++
                        if ($null -eq $r.MinIdleCores -or $idleCores -lt $r.MinIdleCores) { $r.MinIdleCores = $idleCores }
                        if ($totCores -gt $r.TotalCores) { $r.TotalCores = $totCores }
                        if ($bgSteal -gt $r.MaxBgSteal) { $r.MaxBgSteal = $bgSteal }
                        if ($idleCores -lt 1.0) { $r.LowIdleSecs++ }
                    }
                }
            }
            continue
        }
        if ($target -eq 'victory_gpu::host') {
            if ($msg.IndexOf(' draws/frame, dropped ') -ge 0) {
                $f = $fpsRe.Match($msg)
                if ($f.Success) {
                    if ($details -and [int]$f.Groups[1].Value -gt 0) { $r.Stage = 6 }
                    if (-not $r.World -and [int]$f.Groups[1].Value -ge 1000) { $r.World = $at }
                    if ($r.World) {
                        $r.Dropped.Add([double]::Parse($f.Groups[2].Value, $inv))
                        if ($details) { $r.Making.Add(@{ At = $at; Pending = [int]$f.Groups[3].Value }) }
                        $r.DroppedIndirect.Add([double]::Parse($f.Groups[4].Value, $inv))
                    }
                }
                continue
            }
            if ($msg.IndexOf('windows of title memory outside buffers:') -ge 0) {
                $um = $unsizedRe.Match($msg)
                if ($um.Success) {
                    $r.HasUnsized = $true
                    $uN = [int]$um.Groups[1].Value; $uMB = [int]$um.Groups[2].Value
                    $r.UnsizedWinLast = $uN; $r.UnsizedWinLastMB = $uMB
                    if ($uMB -gt $r.UnsizedWinPeakMB -or ($uMB -eq $r.UnsizedWinPeakMB -and $uN -gt $r.UnsizedWinPeak)) {
                        $r.UnsizedWinPeak = $uN; $r.UnsizedWinPeakMB = $uMB
                    }
                }
                continue
            }
            if ($msg.StartsWith('new memory waited for ')) {
                $rm = $resRe.Match($msg)
                if ($rm.Success) {
                    $r.MakeResidentCount = [math]::Max($r.MakeResidentCount, [int]$rm.Groups[1].Value)
                    $r.MakeResidentMs = [math]::Max($r.MakeResidentMs, [double]::Parse($rm.Groups[2].Value, $inv))
                    $r.MakeResidentMaxMs = [math]::Max($r.MakeResidentMaxMs, [double]::Parse($rm.Groups[3].Value, $inv))
                }
                continue
            }
            if ($msg.StartsWith("the texture queue's room:")) {
                $tm = $roomRe.Match($msg)
                if ($tm.Success) {
                    $r.VramPeakMB = [math]::Max($r.VramPeakMB, [int]$tm.Groups[1].Value)
                    $r.VramBudgetMB = [int]$tm.Groups[2].Value
                }
                continue
            }
        }
        if ($target -eq 'victory_gpu::copystat' -and $msg -match '^memory: (\d+) MB private \((\d+) MB of it in memory; the PC has (\d+) MB free') {
            $r.RamPrivLast = [int]$Matches[1]
            $ws = [int]$Matches[2]; $av = [int64]$Matches[3]
            $r.RamWsLast = $ws; $r.RamWsPeak = [math]::Max($r.RamWsPeak, $ws)
            $r.AvailRamLast = $av; $r.AvailRamMin = [math]::Min($r.AvailRamMin, $av)
            continue
        }
        if ($target -eq 'victory_gpu::streamline' -or $target -like 'victory_gpu::streamline::*') {
            if ($msg -match 'FG selection: requested=(\S+) chosen=(.+?) reason=(\S+)') {
                $r.FgRequested = $Matches[1]; $r.FgChosen = $Matches[2]; $r.FgReason = $Matches[3]
                continue
            }
            if ($msg -match 'Streamline FG/Reflex device state: dlss_g_ready=(true|false) reflex_active=(true|false) pcl_active=(true|false)') {
                $r.ReflexActive = ($Matches[2] -eq 'true')
                $r.PclActive = ($Matches[3] -eq 'true')
                if ($msg -match 'reflex_code=(-?\d+)') { $r.ReflexCode = $Matches[1] }
                continue
            }
            if ($msg -match 'Streamline: Reflex low latency on' -and $null -eq $r.ReflexActive) {
                if ($msg -match 'code=(\d+)') { $r.ReflexActive = ($Matches[1] -eq '0'); $r.ReflexCode = $Matches[1] }
                continue
            }
            if ($msg.IndexOf('FG fell back to 1X OUT') -ge 0) {
                $fb = if ($msg -match 'code=(-?\d+)\s+result=([^\s"]+)') { "code $($Matches[1]) ($($Matches[2]))" } elseif ($msg -match 'reason=(\S+)') { $Matches[1] } else { 'device/options failed' }
                if ($r.FgFallback1x.Count -lt 2 -and -not $r.FgFallback1x.Contains($fb)) { $r.FgFallback1x.Add($fb) }
                continue
            }
            if ($target -eq 'victory_gpu::streamline::untagged') {
                if ($msg -match 'showed no generated frame') {
                    if ($msg -match '\btotal=(\d+)') { $r.FgDropsTotal = [math]::Max($r.FgDropsTotal, [int]$Matches[1]) }
                    if ($msg -match '\bcount=(\d+)') { $r.FgDropsCount += [int]$Matches[1] }
                } elseif ($msg -match 'without depth or motion vectors tagged') {
                    if ($msg -match '\btotal=(\d+)') { $r.FgUntaggedTotal = [math]::Max($r.FgUntaggedTotal, [int]$Matches[1]) }
                }
                continue
            }
            if ($target -eq 'victory_gpu::streamline::fsr') {
                if ($msg -match 'is missing; it stays off') { $r.FsrNote = 'DLLs missing' }
                elseif ($msg -match 'stays off: it needs DLSS') { $r.FsrNote = 'needs DLSS' }
                elseif ($msg -match 'context was not made') { $r.FsrNote = 'context creation failed' }
                continue
            }
            if ($msg -match '^FSR 3 frame generation: (\d+) presents with it on .*?, (\d+) off, (\d+) prepare dispatches failed') {
                $r.FsrOn += [int]$Matches[1]; $r.FsrOff += [int]$Matches[2]; $r.FsrFailed += [int]$Matches[3]
                if ([int]$Matches[1] -gt 0) { $r.FgOn = $true }
                continue
            }
            $f = $fgRe.Match($msg)
            if ($f.Success) {
                $el = if ($lastFg) { ($at - $lastFg).TotalSeconds } else { 0 }
                $lastFg = $at
                if ([int]$f.Groups[1].Value -gt 0) { $r.FgOn = $true }
                if ($r.World -and $el -gt 0 -and [int]$f.Groups[1].Value -gt 0) { $r.Shown.Add([double]$f.Groups[3].Value / $el) }
                if ($f.Groups[4].Success) { $r.FgStatusLast = $f.Groups[4].Value }
                if ($f.Groups[5].Success) { $r.FgDropsTotal = [math]::Max($r.FgDropsTotal, [int]$f.Groups[5].Value) }
                if ($f.Groups[6].Success) { $r.FgUntaggedTotal = [math]::Max($r.FgUntaggedTotal, [int]$f.Groups[6].Value) }
                if ($f.Groups[7].Success) { $r.ReflexActive = ($f.Groups[7].Value -eq 'true') }
                if ($f.Groups[8].Success) { $r.PclActive = ($f.Groups[8].Value -eq 'true') }
                continue
            }
            if (-not $r.Adapter -and $msg -match 'Streamline loaded .*adapter="([^"]+)"') { $r.Adapter = $Matches[1] }
            if (-not $r.Driver -and $msg -match 'driver (\d+\.\d+)') { $r.Driver = $Matches[1] }
            continue
        }
        if ($target -eq 'victory_gpu::host::vfg') {
            if ($msg -match 'NVIDIA VFG generated frames presented') { $r.VfgGenerated = $true; $r.FgOn = $true }
            elseif ($msg -match 'Could not start NVIDIA VFG worker') { $r.VfgNote = 'start failed (1X fallback)' }
            elseif ($msg -match 'NVIDIA VFG stopped; presenting rendered frames') { $r.VfgNote = 'stopped (1X fallback)' }
            elseif ($msg -match 'NVIDIA VFG pair exceeded 500 ms') { if (-not $r.VfgNote) { $r.VfgNote = '500ms timeout (1X fallback)' } }
            continue
        }
        if ($target -eq 'victory_gpu::hwrt' -or $msg.StartsWith('hardware RT') -or $msg.StartsWith('hardware DXR 1.1') -or $msg.StartsWith('VICTORY_HW_RT=')) {
            $r.RtSeen = $true
            if ($msg -match 'hardware DXR 1\.1 RT manager initialized') { $r.RtInit = 'DXR 1.1 active' }
            elseif ($msg -match 'lacks DXR 1\.1') { $r.RtInit = 'GPU lacks DXR 1.1' }
            elseif ($msg -match 'failed to initialize DXR 1\.1') { $r.RtInit = 'DXR 1.1 init failed' }
            elseif ($msg -match '^hardware RT BLAS memory: budget (\d+) MB, live (\d+) MB \((\d+) BLAS\).*?evicted (\d+) \((\d+) MB\)') {
                $r.RtBlasBudgetMB = [int]$Matches[1]; $r.RtBlasMB = [int]$Matches[2]; $r.RtBlasLive = [int]$Matches[3]
                $r.RtEvicted = [int]$Matches[4]; $r.RtEvictedMB = [int]$Matches[5]
            } elseif ($msg -match '^hardware RT: BLAS live (\d+).*?TLAS live (\d+).*?evicted (\d+).*?AS memory (\d+) MB') {
                $r.RtBlasLive = [int]$Matches[1]; $r.RtTlasLive = [int]$Matches[2]
                if ([int]$Matches[3] -gt $r.RtEvicted) { $r.RtEvicted = [int]$Matches[3] }
                if ($r.RtBlasMB -eq 0) { $r.RtBlasMB = [int]$Matches[4] }
            } elseif ($msg -match '^hardware RT budget .*?deferred builds (\d+), rehydrates (\d+), refits (\d+);.*?at most \d+ waiting, (\d+) now; frames with a backlog (\d+)') {
                $r.RtBuildDeferred = [int]$Matches[1] + [int]$Matches[2]
                $r.RtRefitDeferred = [int]$Matches[3]
                $r.RtWaitingNow = [int]$Matches[4]
                $r.RtBacklogFrames = [int]$Matches[5]
            }
            continue
        }
    }
    }
    finally { $reader.Dispose() }
    $r.Budget = [math]::Max($budgetSeconds.Count, $keptSeconds.Count)
    $r.FirstErrors = @($errorKinds.Values | ForEach-Object { if ($_.N -gt 1) { "$($_.N)x $($_.Text)" } else { $_.Text } })
    $r.UniqueWarnings = $warnKinds.Count
    $r.LastWarnings = @($warnKinds.Values | Sort-Object Seq | Select-Object -Last 5 | ForEach-Object { if ($_.N -gt 1) { "$($_.N)x $($_.Text)" } else { $_.Text } })
    if ($r.FgDropsTotal -eq 0 -and $r.FgDropsCount -gt 0) { $r.FgDropsTotal = $r.FgDropsCount }
    $r.ExeArg = Get-HeaderExePath $r.Header
    $hSw = Get-HeaderSwitches $r.Header
    if ($hSw.Contains('VICTORY_LOG')) { $r.LogLevelHint = $hSw['VICTORY_LOG'] }
    if ($hSw.Contains('VICTORY_ADAPTER')) { $r.HeaderAdapter = Get-HeaderPathValue $r.Header 'VICTORY_ADAPTER' }
    return $r
}

# The settings the run had, from the launcher's first line ("# console=... switches: K=V ...").
function Get-ModeText([string]$Header) {
    if (-not $Header) { return '' }
    $sw = Get-HeaderSwitches $Header
    $console = if ($Header -match 'console=(\S+)') { $Matches[1] } else { '' }
    $build = if ($Header -match 'build=(\S+)') { $Matches[1] } else { '' }
    $dlss = if ($sw.VICTORY_DLSS -eq '1') {
        $dm = if ($sw.VICTORY_DLSS_MODE) { $sw.VICTORY_DLSS_MODE } elseif ($sw.VICTORY_MENU_DLSS -and $sw.VICTORY_MENU_DLSS -ne 'off') { $sw.VICTORY_MENU_DLSS } else { 'on' }
        "DLSS $dm"
    } else { 'no DLSS' }
    $fg = if ($sw.VICTORY_FRAMEGEN -eq '1') {
        "frame generation $(if ($sw.VICTORY_FRAMEGEN_X) { $sw.VICTORY_FRAMEGEN_X } else { 2 })x"
    } elseif ($sw.VICTORY_FSR_FRAMEGEN -eq '1' -and $sw.VICTORY_FRAMEGEN_X -ne '0') {
        "FSR 3 frame generation $(if ($sw.VICTORY_FRAMEGEN_X) { $sw.VICTORY_FRAMEGEN_X } else { 2 })x"
    } elseif ($sw.VICTORY_VFG_X -match '^[2-6]$') {
        "NVIDIA VFG $($sw.VICTORY_VFG_X)x"
    } else { 'no frame generation' }
    $fast = $sw.VICTORY_MENU_FPS -eq '1000'
    $parts = @($(if ($console -eq 'series-s') { 'Series S' } elseif ($console -eq 'series-x') { "Series X $($sw.VICTORY_MENU_RES)" } else { $console }), $dlss, $fg)
    if ($fast) { $parts += 'no frame cap' }
    if ($build -and $build -ne 'release') { $parts += "$build build" }
    # The launcher's mode where these settings are one of its six (F1 may have changed them since).
    $key = "$console|$($sw.VICTORY_DLSS_MODE)|$($sw.VICTORY_FRAMEGEN)|$fast"
    $mode = @{ 'series-x|quality|1|False' = 1; 'series-x|quality||False' = 2; 'series-x|quality|0|False' = 2; 'series-s|quality|1|False' = 3
        'series-x|performance|1|False' = 4; 'series-s|performance|1|True' = 5; 'series-x|performance|1|True' = 6 }[$key]
    return (($parts | Where-Object { $_ }) -join ', ') + $(if ($mode) { " (mode $mode)" } else { '' })
}

# This fork's version, '' where none is found (never throws): git describe where the folder is a clone; else, in a
# copy from the zip, HOW-TO-RUN.md's third line ("This folder is **<name>, stable v1.7** (1 Dec 2026)") or FORK.md's
# heading ("## What it changes (stable v1.7, 1 Dec 2026)"): only "stable vX.Y" and the date are taken; else the
# newest release named in docs\STABLE-V1.md.
function Get-ForkVersion([string]$Root = $repo) {
    try {
        if ((Test-Path -LiteralPath (Join-Path $Root '.git')) -and (Get-Command git -ErrorAction SilentlyContinue)) {
            $v = & git -C $Root describe --tags --always 2>$null
            if ($LASTEXITCODE -eq 0 -and "$v".Trim()) { return "$v".Trim() }
        }
    }
    catch { }
    $verRe = '(?i)stable[ -]v(\d+(?:\.\d+)*)'
    $dateRe = '\b(\d{1,2} [A-Z][a-z]{2,8} \d{4})\b'
    try {
        $how = Join-Path $Root 'HOW-TO-RUN.md'
        if (Test-Path -LiteralPath $how) {
            $third = @(Get-Content -LiteralPath $how -TotalCount 3 -Encoding UTF8)
            if ($third.Count -ge 3 -and $third[2] -match $verRe) {
                $v = "stable v$($Matches[1])"
                if ($third[2] -match $dateRe) { $v += " ($($Matches[1]))" }
                return $v
            }
        }
    }
    catch { }
    try {
        $fork = Join-Path $Root 'FORK.md'
        if (Test-Path -LiteralPath $fork) {
            foreach ($line in [IO.File]::ReadAllLines($fork)) {
                if ($line -match '^#+ What it changes' -and $line -match $verRe) {
                    $v = "stable v$($Matches[1])"
                    if ($line -match $dateRe) { $v += " ($($Matches[1]))" }
                    return $v
                }
            }
        }
    }
    catch { }
    try {
        $doc = Join-Path $Root 'docs\STABLE-V1.md'
        if (Test-Path -LiteralPath $doc) {
            $best = $null
            foreach ($m in [regex]::Matches([IO.File]::ReadAllText($doc), '(?m)^#+ (stable-v(\d+(?:\.\d+)*))')) {
                $ver = [version]($m.Groups[2].Value + $(if ($m.Groups[2].Value -notmatch '\.') { '.0' } else { '' }))
                if (-not $best -or $ver -gt $best.V) { $best = @{ V = $ver; Name = $m.Groups[1].Value } }
            }
            if ($best) { return $best.Name }
        }
    }
    catch { }
    return ''
}

# Use event data, whose field names and positions do not depend on the display language.
function Read-CrashRecord([string]$Provider, [xml]$Xml) {
    $data = @{}; $values = @()
    foreach ($field in $Xml.SelectNodes("/*[local-name()='Event']/*[local-name()='EventData']/*[local-name()='Data']")) {
        $values += $field.InnerText
        if ($field.GetAttribute('Name')) { $data[$field.GetAttribute('Name')] = $field.InnerText }
    }
    if ($Provider -eq 'Application Error') {
        if ($data.AppName) { $app = $data.AppName; $module = $data.ModuleName; $code = $data.ExceptionCode; $offset = $data.FaultingOffset }
        elseif ($values.Count -ge 8) { $app, $module, $code, $offset = $values[0,3,6,7] }
        else { return }
    } elseif ($Provider -eq 'Windows Error Reporting') {
        if ($data.EventName -notin @('APPCRASH','BEX','BEX64')) { return }
        $app = $data.P1; $module = $data.P4
        if ($data.EventName -eq 'APPCRASH') { $code = $data.P7; $offset = $data.P8 }
        else { $code = $data.P8; $offset = $data.P7 }
    } else { return }
    if ([IO.Path]::GetFileName($app) -ne 'victory.exe') { return }
    $leaf = [IO.Path]::GetFileName($module)
    if ($leaf -notmatch '^[\w.-]+\.(dll|exe)$') { $leaf = 'unknown' }
    $hex = { param($v) if ($v -match '^(?:0x)?([0-9a-f]{1,16})$') { '0x' + $Matches[1].ToUpperInvariant() } else { 'unknown' } }
    return @{ Module = $leaf; Code = (& $hex $code); Offset = (& $hex $offset); Provider = $Provider }
}

function Get-RunCrash($From, $To, $NextStart) {
    $result = @{ Records = @(); Status = '' }
    if (-not $From -or -not $To) { $result.Status = 'run time unavailable'; return $result }
    $start = $To.AddMinutes(-3); if ($start -lt $From) { $start = $From }
    $end = $To.AddMinutes(3)
    if ($NextStart -and $NextStart -le $end) { $end = $NextStart.AddTicks(-1) }
    if ($end -lt $start) { return $result }
    try {
        $filter = @{ LogName = 'Application'; Id = @(1000,1001); StartTime = $start; EndTime = $end }
        # Get-WinEvent is newest first. Match victory.exe before keeping one per provider.
        $seen = @{}
        foreach ($ev in (Get-WinEvent -FilterHashtable $filter -ErrorAction Stop)) {
            $provider = $ev.ProviderName
            if ($provider -notin @('Application Error','Windows Error Reporting') -or $seen[$provider]) { continue }
            $record = Read-CrashRecord $provider ($ev.ToXml())
            if ($record) { $record.At = $ev.TimeCreated; $result.Records += $record; $seen[$provider] = $true }
            if ($seen.Count -eq 2) { break }
        }
    } catch {
        if ($_.Exception -is [UnauthorizedAccessException] -or $_.CategoryInfo.Category -eq 'PermissionDenied') { $result.Status = 'access denied' }
        elseif ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') { $result.Status = 'could not be read' }
    }
    return $result
}

function Get-FailureLines($Run, $Crash, [string]$Build, [string]$Windows, $From, $To) {
    $tail = @($Run.Tail.ToArray())
    $terminal = ($tail -join [Environment]::NewLine)
    $errorEnd = $terminal -match '(?m)^(?:\S+Z\s+ERROR\s|Error:|thread .*panicked at|fatal error:)'
    if ($Run.World -and -not $Run.Layer -and -not $Run.DeviceRemoved -and -not $Crash.Records.Count -and
        ($Run.ExitCode -eq '0' -or (-not $Run.ExitCode -and (-not $errorEnd -or $Run.Closed)))) { return }

    $layer = $Run.Layer
    if (-not $layer) { $layer = Find-LayerNote $From $To }
    $hdrSw = Get-HeaderSwitches $Run.Header
    $switches = [ordered]@{}
    foreach ($name in 'READ_BOUNCE','COMPILER_GUARD','AMD_SIZE_HANDLE','LIST_TWINS_MOVED','DLSS','FRAMEGEN') {
        $key = 'VICTORY_' + $name
        $switches[$key] = if ($hdrSw.Contains($key)) { $hdrSw[$key] } else { 'unset' }
        if ($switches[$key] -match '[\\/]') { $switches[$key] = '<path>' }
    }
    'Switches: ' + (($switches.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' ')
    if ($layer) {
        "Layer:     $($layer.Summary)"
        if ($layer.Frames.Count) { 'Frames:    ' + ($layer.Frames -join ' < ') }
    }
    if ($Run.DeviceRemoved -or $Run.DredState -or $Run.DredFault -or $Run.DredBreadcrumb) {
        $gpuParts = @()
        if ($Run.DeviceRemoved) { $gpuParts += "reason: $($Run.DeviceRemoved)" }
        if ($Run.DredState) { $gpuParts += "DRED: $($Run.DredState)" }
        if ($Run.DredFault) { $gpuParts += "page fault: $($Run.DredFault)" }
        if ($Run.DredBreadcrumb) { $gpuParts += "stopped: $($Run.DredBreadcrumb)" }
        if ($Run.LastSubmission) { $gpuParts += $Run.LastSubmission }
        "GPU fault: $($gpuParts -join '; ')"
    }
    $infoSuppressed = ($Run.InfoLines -eq 0) -and (($Run.WarnLines -gt 0) -or ($Run.Errors -gt 0) -or ($Run.LogLevelHint -match '^(warn|error|off)$'))
    $stages = 'no startup step logged','launcher','device','shader model check','first shaders translated','first pipelines made','first frame'
    $stage = if ($Run.World) { 'world' }
        elseif ($infoSuppressed -and $Run.Stage -ge 6) { 'rendering (INFO lines suppressed; world telemetry unavailable)' }
        else { $stages[$Run.Stage] + ' (log ends before world)' }
    "Last step: $stage$(if ($null -ne $Run.ExitCode) { ", process exit $($Run.ExitCode)" })"
    $card = if ($Run.HostCard) { $Run.HostCard } elseif ($infoSuppressed) { 'not logged (INFO lines suppressed)' } else { 'not logged' }
    "Direct3D:  host card $card | highest shader model $(if ($Run.Model) { $Run.Model } else { 'not logged' })"
    $core = $null; $runtime = 'could not check'; $sdk = 'could not check'
    try {
        if ($Build -notin @('release','diag')) { $Build = 'release' }
        $bin = Join-Path $repo "target\$Build"
        $menuPlay = Get-HeaderPathValue $Run.Header 'VICTORY_MENU_PLAY'
        $playDir = if ($menuPlay -and $menuPlay -match '\.exe$') { try { Split-Path -Parent $menuPlay } catch { '' } } else { '' }
        $corePaths = @(Join-Path $bin 'D3D12\D3D12Core.dll')
        if ($playDir) { $corePaths += Join-Path $playDir 'D3D12\D3D12Core.dll' }
        $coreFile = $corePaths | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf -ErrorAction SilentlyContinue } | Select-Object -First 1
        $core = [bool]$coreFile
        if ($core) {
            $version = (Get-Item -LiteralPath $coreFile).VersionInfo
            $runtime = "present ($($version.FileMajorPart).$($version.FileMinorPart).$($version.FileBuildPart).$($version.FilePrivatePart))"
        } elseif ($Windows -match 'Windows 11') {
            $runtime = 'not needed (Windows 11)'
        } else { $runtime = 'missing' }
        $slFiles = 'sl.interposer.dll','sl.common.dll','sl.dlss.dll','sl.dlss_g.dll','sl.reflex.dll','sl.pcl.dll','nvngx_dlss.dll','nvngx_dlssg.dll'
        $headerSl = Get-HeaderPathValue $Run.Header 'VICTORY_STREAMLINE_DIR'
        $appHome = if ($env:VICTORY_HOME) { $env:VICTORY_HOME } elseif ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA 'victory' } else { '' }
        $slCands = @()
        foreach ($d in @(
            $env:VICTORY_STREAMLINE_DIR,
            $headerSl,
            (Join-Path $repo 'nvidia-sdk\Streamline\bin\x64'),
            $(if ($appHome) { Join-Path $appHome 'nvidia-sdk\Streamline\bin\x64' }),
            $playDir
        )) {
            if ($d -and $slCands -notcontains $d) { $slCands += $d }
        }
        $bestPresent = 0
        foreach ($d in $slCands) {
            if (-not (Test-Path -LiteralPath $d -PathType Container -ErrorAction SilentlyContinue)) { continue }
            $present = @($slFiles | Where-Object { Test-Path -LiteralPath (Join-Path $d $_) -PathType Leaf }).Count
            if ($present -gt $bestPresent) { $bestPresent = $present }
            if ($bestPresent -eq $slFiles.Count) { break }
        }
        $sdk = "NVIDIA $bestPresent/$($slFiles.Count) files | AMD FSR 3 $(if (Test-FsrFiles (Get-FsrDir $repo)) { 'present' } else { 'missing or incomplete' })"
    } catch { }
    "Files now: D3D12Core.dll $runtime | $sdk"
    if ($Run.Header -match '\bcard8=(on|off)\b') { "Profile:   8 GB profile $($Matches[1])" }
    if (-not $Run.Reasons.Count -and $Run.Header -match '\bVICTORY_AMD_SIZE_HANDLE=1\b' -and
        $Run.Header -notmatch '\bVICTORY_DLSS=1\b' -and $Run.Header -match '^# console=series-s\b') {
        'Launcher:  AMD compatibility settings, Series S game upscaling'
    }
    if ($Run.Header -match '\bVICTORY_FSR_FRAMEGEN=1\b') {
        "Launcher:  FSR 3 frame generation requested$(if ($Run.Header -match '\bVICTORY_FRAMEGEN_X=0\b') { ', initially off' })"
    }
    foreach ($reason in $Run.Reasons) { "Launcher:  $reason" }
    foreach ($record in $Crash.Records) {
        "$($record.Provider): $($record.Module), exception $($record.Code), fault offset $($record.Offset)"
    }
    if ($Crash.Status) { "Application log: $($Crash.Status)" }
    elseif (-not $Crash.Records.Count) { 'Application log: no matching victory.exe crash' }
    $record = $Crash.Records | Where-Object { $_.Provider -eq 'Application Error' } | Select-Object -First 1
    if (-not $record) { $record = $Crash.Records | Select-Object -First 1 }
    $tagged = '^victory-image-[\da-f]{16}-p[\da-f]{8}\.dll$'
    $foreign = $layer.ForeignImage -or @(@($layer) + $Crash.Records | Where-Object { $_.Module -match $untaggedImage }).Count -gt 0
    $fault = if ($layer.Code) { $layer } else { $record }
    $early = $fault.At -and $Run.First -and $fault.At.ToUniversalTime() -ge $Run.First -and
        $fault.At.ToUniversalTime() -le $Run.First.AddSeconds(15)
    $verdict = if ($foreign) { "this crash record is from another build of the program, not from this folder's victory.exe" }
        elseif ($early -and $fault.Code -eq '0x80000003' -and $fault.Module -match $tagged) {
            if ($fault.Offset -match '^0x0*2219650$' -and $Run.Header -match '^# console=series-s\b' -and $Run.Stage -eq 6 -and -not $Run.World) {
                'Series S with DLAA (fixed in v1.9.17; on older versions put VICTORY_MENU_DLSS=quality in victory-settings.txt)'
            } elseif ($fault.Offset -notmatch '^0x0*22106e0$') { 'the game stopped at an early breakpoint (cause unknown)' }
            elseif ($switches.VICTORY_READ_BOUNCE -eq '1') { 'the game stopped at its own start-up check within seconds although the read bounce was on' }
            else { 'the game stopped at its own start-up check within seconds (known on Windows 10: one large file read comes back wrong; from v1.9.14 the launcher sets VICTORY_READ_BOUNCE=1 on Windows 10 against it)' }
        }
        elseif ($fault -and $fault.Module -eq 'amdxc64.dll') { "the shader compiler of the card's driver crashed ($($fault.Module))" }
        elseif ($fault -and $fault.Module -eq 'nvwgf2umx.dll') { "the NVIDIA graphics driver crashed ($($fault.Module))" }
        elseif ($fault.Code -eq '0xc0000005' -and $fault.Module -and $fault.Module -notin @('victory.exe','unknown') -and $fault.Module -notlike 'victory-image-*') {
            "access violation in $($fault.Module) ($($fault.Code))"
        }
        elseif ($record -and $record.Code -eq '0x8007000E') { 'ran out of memory (0x8007000E)' }
        elseif ($layer.Code) { "victory.exe crashed ($($layer.Code))" }
        elseif ($record) { "victory.exe crashed in $($record.Module) ($($record.Code))" }
        elseif ($Run.DeviceRemoved -match '0x887A0006') { 'GPU device hung / TDR (DXGI_ERROR_DEVICE_HUNG 0x887A0006)' }
        elseif ($Run.DeviceRemoved -match '0x887A0005') { 'GPU device removed (DXGI_ERROR_DEVICE_REMOVED 0x887A0005)' }
        elseif ($Run.DeviceRemoved -match '0x887A0007') { 'GPU device reset (DXGI_ERROR_DEVICE_RESET 0x887A0007)' }
        elseif ($Run.DeviceRemoved -match '0x887A0020') { 'GPU driver internal error (DXGI_ERROR_DRIVER_INTERNAL_ERROR 0x887A0020)' }
        elseif ($Run.DeviceRemoved) { "host GPU device removed ($($Run.DeviceRemoved))" }
        elseif ($Run.Rejected -and $Windows -match 'Windows 10' -and $core -eq $false) { "Windows 10 without Microsoft's newer Direct3D 12 runtime: double-click Get-D3D12.cmd" }
        elseif ($Run.Rejected) { 'Direct3D 12 rejected the required shader model or root signature' }
        elseif ($Run.Closed) { 'closed by the user' }
        elseif ($terminal -match '(?im)^(?:\S+Z\s+ERROR\s|Error:|fatal error:).*0x8007000E' -or $Run.ExitCode -eq '-2147024882') { 'ran out of memory (0x8007000E)' }
        elseif ($infoSuppressed -and $Run.Stage -ge 6 -and $Run.Oom -gt 0) { 'pipeline out of memory (0x8007000E) during run; INFO logging was suppressed (remove VICTORY_LOG=warn for full telemetry)' }
        elseif ($infoSuppressed -and $Run.Stage -ge 6) { 'rendering ran with INFO logging suppressed (remove VICTORY_LOG=warn for FPS, GPU and world telemetry)' }
        else { 'not known: send this report' }
    "Verdict:   $verdict"
    foreach ($line in $tail) {
        # The command header contains arbitrary environment values, and title output can contain save/player names.
        $safe = if ($line.StartsWith('# console=')) { '# launcher settings (see Mode)' }
            elseif ($line -match '^(.+?\s(?:INFO|WARN|ERROR|DEBUG|TRACE)\s+title:).*') { "$($Matches[1]) <title text omitted>" }
            else { $line }
        "Tail: $safe"
    }
}

# ---- The report ----------------------------------------------------------------------------------------------

function Get-ReportLines([string]$LogPath, [string]$Game) {
    $out = New-Object System.Collections.Generic.List[string]
    $say = { param($s) if ($s) { $out.Add($s) } }
    $gb = { param($mb) ([double]$mb / 1024).ToString('0.#', $inv) }
    & $say "Xiaohu run report, made $((Get-Date).ToString('yyyy-MM-dd HH:mm', $inv)) (no names or paths in it)"

    $run = $null
    if ($LogPath) { try { $run = Read-RunLog $LogPath } catch { $run = $null } }

    # This PC.
    try {
        $cv = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' -ErrorAction Stop
        $prod = "$($cv.ProductName)"; if ([int]$cv.CurrentBuild -ge 22000) { $prod = $prod -replace 'Windows 10', 'Windows 11' }
        & $say "Windows:   $prod $($cv.DisplayVersion), build $($cv.CurrentBuild).$($cv.UBR)"
    }
    catch { }
    try {
        # (Get-ItemPropertyValue: Get-ItemProperty on this key throws under pwsh 7, a value there it cannot cast.)
        $cpu = "$(Get-ItemPropertyValue 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0' -Name ProcessorNameString -ErrorAction Stop)".Trim() -replace '\s+', ' '
        & $say "Processor: $cpu, $([Environment]::ProcessorCount) threads"
    }
    catch { }
    $checks = $false
    try { . (Join-Path $PSScriptRoot 'launch-checks.ps1'); $checks = [bool](Get-Command Get-LaunchReadings -ErrorAction SilentlyContinue) } catch { }
    if ($checks) {
        try {
            $r = Get-LaunchReadings $Game ''
            if ($r.RamMB -gt 0) { & $say "Memory:    RAM $(& $gb $r.RamMB) GB; RAM and page files together (commit limit) about $(& $gb $r.CommitMB) GB" }
            $pages = @($r.PageDrives | ForEach-Object { "$($_.TrimEnd('\')) ($(& $gb $r.FreeMB[$_]) GB free)" })
            & $say "Page file: $(if ($pages.Count) { 'on ' + ($pages -join ', ') } else { 'none' })"
            $power = if ($r.OnBattery) { 'on battery now' } else { 'plugged in now' }
            if ($r.PowerSaver) { $power += ', Windows saves power (power saver or best power efficiency)' }
            & $say "Power:     $power"
            $h = Get-HagsState
            if ($h) { & $say "GPU scheduling (hardware-accelerated): $(@{ on = 'on'; default = 'default (on in Windows 11)'; off = 'off' }[$h])" }
        }
        catch { }
    }
    try {
        # Resolve (Name, DedicatedMB, DriverVersion) atomically from the same adapter so hybrid AMD iGPU + NVIDIA
        # dGPU laptops never report the iGPU name/driver with the dGPU's VRAM.
        $loggedName = if ($run -and $run.Adapter) { $run.Adapter } elseif ($run -and $run.HostCard -and $run.HostCard -ne 'WARP') { $run.HostCard } else { '' }
        $adapterHint = if ($loggedName) { $loggedName } elseif ($run -and $run.HeaderAdapter) { $run.HeaderAdapter } else { $env:VICTORY_ADAPTER }
        $selected = if ($checks -and (Get-Command Get-SelectedCard -ErrorAction SilentlyContinue)) { Get-SelectedCard $adapterHint } else { $null }
        $name = ''; $mb = [int64]0; $cardDrv = ''
        if ($loggedName) {
            $name = $loggedName
            if ($selected -and $selected.Name -eq $loggedName) {
                $mb = [int64]$selected.DedicatedMB
                $cardDrv = [string]$selected.DriverVersion
            }
        } elseif ($selected -and $selected.Name) {
            $name = [string]$selected.Name
            $mb = [int64]$selected.DedicatedMB
            $cardDrv = [string]$selected.DriverVersion
        } else {
            $vc = @(Get-CimInstance Win32_VideoController -OperationTimeoutSec 3 -ErrorAction SilentlyContinue)
            $card = $vc | Where-Object { $_.Name -match 'NVIDIA|GeForce|Quadro|Radeon(?:\(TM\))?\s+(?:RX|PRO)|Arc(?:\(TM\))?\s+[AB]\d{3}' } | Select-Object -First 1
            if (-not $card) { $card = $vc | Where-Object { $_.Name -match 'NVIDIA|AMD|Radeon|Arc' } | Select-Object -First 1 }
            if ($card) { $name = $card.Name; $cardDrv = "$($card.DriverVersion)" }
        }
        if ($mb -le 0 -and $run -and $run.StartupVramMB -gt 0) { $mb = $run.StartupVramMB }
        $drv = @()
        if ($run -and $run.Driver) { $drv += "driver $($run.Driver)" }
        elseif ($run -and $run.StartupDriver) { $drv += "driver $($run.StartupDriver)" }
        if ($cardDrv -and (-not $run -or $cardDrv -ne $run.StartupDriver)) { $drv += "($cardDrv)" }
        if ($name) { & $say "Card:      $name$(if ($mb -gt 0) { ", $mb MB of its own memory" })$(if ($run -and $run.StartupDxgiBudgetMB -gt 0) { ", DXGI budget $($run.StartupDxgiBudgetMB) MB" })$(if ($drv) { ', ' + ($drv -join ' ') })" }
    }
    catch { }
    try {
        $ver = Get-ForkVersion
        $build = if ($run -and $run.Header -match 'build=(\S+)') { $Matches[1] } elseif ($run -and $run.BuildProfile) { $run.BuildProfile } else { 'release' }
        $exe = Join-Path $repo "target\$build\victory.exe"
        $hash = if (Test-Path -LiteralPath $exe) { (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.Substring(0, 8) } else { '' }
        $logBuild = if ($run -and $run.BuildRev) { ", log build $($run.BuildRev)$(if ($run.BuildProfile) { " ($($run.BuildProfile))" })" } else { '' }
        if ($ver -or $hash -or $logBuild) { & $say "Fork:      $(if ($ver) { $ver } else { 'version not known' })$(if ($hash) { ", victory.exe SHA-256 $hash" })$logBuild" }
    }
    catch { }

    # The run.
    if (-not $LogPath) { & $say 'Run log:   none found (start the game once through Xiaohu-Launcher.cmd or PLAY_FRAMEGEN.cmd).'; return $out }
    if (-not $run) { & $say 'Run log:   could not be read.'; return $out }
    # Each line on its own: one that fails is left out, the others still come.
    $from = $null; $to = $null; $next = $null
    try {
        $item = Get-Item -LiteralPath $LogPath
        $from = if ($run.First) { $run.First.ToLocalTime() } else { $item.CreationTime }
        $to = if ($run.Last) { $run.Last.ToLocalTime() } else { $item.LastWriteTime }
        & $say "Run:       $($from.ToString('yyyy-MM-dd HH:mm', $inv)) to $($to.ToString('HH:mm', $inv)) ($(($to - $from).TotalMinutes.ToString('0', $inv)) min), log $($item.Name)"
    }
    catch { }
    try {
        $mode = Get-ModeText $run.Header
        if (-not $mode -and $run.StartupConsole) {
            $con = if ($run.StartupConsole -eq 'series-s') { 'Series S' } else { 'Series X' }
            $dlssTxt = if ($run.StartupDlssAvail) { "DLSS $($run.StartupDlssMode)" } else { 'no DLSS' }
            $fgTxt = if ($run.StartupFgSummary -and $run.StartupFgSummary -ne 'off') { "frame gen $($run.StartupFgSummary)" } else { 'no frame gen' }
            $mode = "$con, $dlssTxt, $fgTxt"
        }
        if ($mode) { & $say "Mode:      $mode" }
    } catch { }
    try {
        if ($run.EffectiveSwitches) { & $say "Config:    $($run.EffectiveSwitches)" }
    } catch { }
    if ($run.World) {
        $after = 0.0
        try {
            & $say "World:     shown $([int]($run.World - $run.First).TotalSeconds) s after the start"
            $after = ($run.Last - $run.World).TotalMinutes
        }
        catch { }
        try {
            $fps = Get-Median $run.Fps
            if ($null -ne $fps) {
                $shown = Get-Median $run.Shown
                $shownText = if ($null -ne $shown) { "$($shown.ToString('0.0', $inv)) shown (frame generation)" } elseif ($run.FgOn) { 'shown not measured' } else { 'the same shown (no frame generation)' }
                $medMs = Get-Median $run.MedianMs; $p95Ms = Get-Median $run.P95Ms; $p99Ms = Get-Median $run.P99Ms
                $msTail = if ($null -ne $medMs -and $null -ne $p99Ms) { " (median $($medMs.ToString('0.0', $inv)) ms, p95 $($p95Ms.ToString('0.0', $inv)), p99 $($p99Ms.ToString('0.0', $inv)))" } else { '' }
                & $say "Frames:    median $($fps.ToString('0.0', $inv)) rendered a second, $shownText$msTail, over $($after.ToString('0.0', $inv)) min in the world"
                $per = if ($after -gt 0.1) { ($run.Over50 / $after).ToString('0.0', $inv) } else { "$($run.Over50)" }
                $microPart = if ($run.HasHealth) { "33-50ms: $($run.Micro33To50) (>33ms: $($run.Over33)); " } else { '' }
                $over100Part = if ($run.Over100 -gt 0 -or $run.HasHealth) { ", $($run.Over100) over 100 ms" } else { '' }
                & $say "Slow:      $microPart$per frames over 50 ms a minute ($($run.Over50) in all$over100Part); the longest $($run.Longest.ToString('0', $inv)) ms"
            }
        }
        catch { }
        try {
            $d = Get-Median $run.Dropped; $di = Get-Median $run.DroppedIndirect
            if ($null -ne $d) { & $say "Dropped:   draws a frame without a pipeline: median $($d.ToString('0.#', $inv)), the most $(([double]($run.Dropped | Measure-Object -Maximum).Maximum).ToString('0.#', $inv)); indirect: median $(([double]$di).ToString('0.#', $inv))" }
        }
        catch { }
    }
    elseif ($run.InfoLines -eq 0 -and ($run.WarnLines -gt 0 -or $run.Errors -gt 0 -or $run.LogLevelHint -match '^(warn|error|off)$')) {
        & $say 'World:     not measurable (0 INFO lines in log; VICTORY_LOG=warn/error suppressed 5-second frame stats)'
    }
    else { & $say 'World:     not reached in this log (no 5-second line with 1000 draws or more)' }
    try {
        $hitchPool = @(if ($run.WorldHitches.Count -gt 0) { $run.WorldHitches } else { $run.AllHitches })
        if ($hitchPool.Count -gt 0) {
            $top3 = @($hitchPool | Sort-Object Ms -Descending | Select-Object -First 3 | ForEach-Object { Format-HitchCause $_.Msg $_.Ms })
            & $say "Hitches:   top $(if ($run.WorldHitches.Count -gt 0) { 'world' } else { 'run' }): $($top3 -join ' | ')"
        }
    } catch { }
    try {
        if ($run.CpuSecs -gt 0 -or $null -ne $run.MinIdleCores) {
            $cpuParts = @("min idle $($run.MinIdleCores.ToString('0.00', $inv))/$($run.TotalCores.ToString('0.#', $inv)) cores", "max bg steal $($run.MaxBgSteal.ToString('0.00', $inv)) cores")
            if ($run.CpuSecs -gt 0) { $cpuParts += "$($run.LowIdleSecs)/$($run.CpuSecs) s under 1 idle core" }
            & $say "CPU:       $($cpuParts -join '; ')"
        }
    } catch { }
    try {
        $fgParts = @()
        if ($run.FgChosen) { $fgParts += "$($run.FgChosen) (requested=$($run.FgRequested), reason=$($run.FgReason))" }
        elseif ($run.FgOn) { $fgParts += 'active' }
        elseif ($run.VfgNote) { $fgParts += "VFG ($($run.VfgNote))" }
        elseif ($run.FsrNote) { $fgParts += "FSR 3 ($($run.FsrNote))" }
        if ($null -ne $run.ReflexActive -or $null -ne $run.PclActive) {
            $rStr = if ($null -eq $run.ReflexActive) { '?' } elseif ($run.ReflexActive) { 'on' } else { "off$(if ($run.ReflexCode) { " (code $($run.ReflexCode))" })" }
            $pStr = if ($null -eq $run.PclActive) { '?' } elseif ($run.PclActive) { 'on' } else { 'off' }
            $fgParts += "Reflex=$rStr PCL=$pStr"
        }
        if ($run.FgStatusLast -and $run.FgStatusLast -ne '0x0') { $fgParts += "status=$($run.FgStatusLast)" }
        if ($run.FgFallback1x.Count -gt 0) { $fgParts += "1X fallback: $($run.FgFallback1x -join '; ')" }
        if ($run.FsrOn -gt 0 -or $run.FsrFailed -gt 0) { $fgParts += "FSR presents=$($run.FsrOn) on/$($run.FsrOff) off ($($run.FsrFailed) failed)" }
        if ($run.VfgGenerated -or $run.VfgNote) { $fgParts += "VFG=$(if ($run.VfgNote) { $run.VfgNote } else { 'generated' })" }
        if ($run.FgDropsTotal -gt 0 -or $run.FgUntaggedTotal -gt 0 -or $run.FgOn) {
            $fgParts += "gen-frame drops=$($run.FgDropsTotal)$(if ($run.FgUntaggedTotal -gt 0) { " (untagged=$($run.FgUntaggedTotal))" })"
        }
        if ($fgParts.Count -gt 0) { & $say "FrameGen:  $($fgParts -join '; ')" }
    } catch { }
    try {
        $cacheParts = @()
        if ($run.ShaderKey) { $cacheParts += "key=$($run.ShaderKey)" }
        if ($run.HasShaderCounts) { $cacheParts += "shaders=$($run.ShadersWarm) warm/$($run.ShadersCold) cold" }
        if ($run.HasPipeCounts) { $cacheParts += "pipelines=$($run.PipesLib) lib/$($run.PipesMade) made" }
        if ($run.PipeLibStatus) { $cacheParts += "host-pipelines.bin=$($run.PipeLibStatus)" }
        if ($cacheParts.Count -gt 0) { & $say "Cache:     $($cacheParts -join '; ')" }
    } catch { }
    if ($details) {
        if ($run.Making.Count) {
            $first = $run.Making[0]; $last = $run.Making[-1]
            $half = ($last.At - $first.At).TotalSeconds / 2
            $mid = $run.Making | Sort-Object { [math]::Abs(($_.At - $first.At).TotalSeconds - $half) } | Select-Object -First 1
            & $say "Pipelines being made (world start / middle / end): $($first.Pending) / $($mid.Pending) / $($last.Pending)"
        }
        if ($run.Library) { & $say "Library:   $($run.Library)" }
        foreach ($msg in $run.PipelineWarnings.Values) { & $say "Pipeline warning: $msg" }
        foreach ($msg in $run.PipelineDiag) { & $say "Pipeline detail: $msg" }
    }
    try {
        $vramTail = if ($run.VramPeakMB -gt 0 -and $run.VramBudgetMB -gt 0) { "; peak VRAM $($run.VramPeakMB)/$($run.VramBudgetMB) MB" } else { '' }
        & $say "Memory:    the card's memory past its budget in $($run.Budget) s of the run; $($run.Oom) pipelines refused for want of memory (0x8007000E)$vramTail"
    } catch { }
    try {
        $rmParts = @()
        if ($run.RamWsPeak -gt 0) {
            $avMin = if ($run.AvailRamMin -lt [int64]::MaxValue) { ", min avail $($run.AvailRamMin) MB" } else { '' }
            $privStr = if ($run.RamPrivLast -gt 0) { ", priv $($run.RamPrivLast) MB" } else { '' }
            $rmParts += "RAM peak $($run.RamWsPeak) MB / settled $($run.RamWsLast) MB$privStr$avMin"
        }
        if ($run.PageFaultsTotal -gt 0) { $rmParts += "page faults $($run.PageFaultsTotal) (max +$($run.PageFaultsPeakDelta)/10s)" }
        if ($run.HasUnsized) {
            $sb = if ($run.StreamBound) { ", STREAM_BOUND=$($run.StreamBound)" } else { '' }
            $rmParts += "unsized windows peak $($run.UnsizedWinPeak) ($($run.UnsizedWinPeakMB) MB), settled $($run.UnsizedWinLast) ($($run.UnsizedWinLastMB) MB)$sb"
        }
        if ($run.MakeResidentCount -gt 0) {
            $rmParts += "MakeResident $($run.MakeResidentCount) ($($run.MakeResidentMs.ToString('0.0', $inv)) ms, max $($run.MakeResidentMaxMs.ToString('0.0', $inv)) ms)"
        }
        if ($rmParts.Count -gt 0) { & $say "RAM/Win:   $($rmParts -join '; ')" }
    } catch { }
    try {
        if ($run.RtSeen -or $run.HwRtSwitch -eq '1') {
            $rtParts = @()
            if ($run.RtInit) { $rtParts += $run.RtInit }
            elseif ($run.HwRtSwitch -eq '1') { $rtParts += 'VICTORY_HW_RT=1' }
            if ($run.RtBlasLive -gt 0 -or $run.RtBlasMB -gt 0) {
                $bBud = if ($run.RtBlasBudgetMB -gt 0) { "/$($run.RtBlasBudgetMB) MB" } else { ' MB' }
                $rtParts += "BLAS live $($run.RtBlasLive) ($($run.RtBlasMB)$bBud)"
            }
            if ($run.RtEvicted -gt 0) { $rtParts += "evicted $($run.RtEvicted)$(if ($run.RtEvictedMB -gt 0) { " ($($run.RtEvictedMB) MB)" })" }
            if ($run.RtRefitDeferred -gt 0 -or $run.RtBacklogFrames -gt 0 -or $run.RtWaitingNow -gt 0) {
                $rtParts += "backlog: refits deferred $($run.RtRefitDeferred), builds deferred $($run.RtBuildDeferred), waiting $($run.RtWaitingNow) ($($run.RtBacklogFrames) frames)"
            }
            if ($run.RtSwitches.Count -gt 0) { $rtParts += "switches: $($run.RtSwitches -join ' ')" }
            & $say "RayTrace:  $($rtParts -join '; ')"
        }
    } catch { }
    try {
        & $say "Errors:    $($run.Errors) ERROR lines$(if ($run.Errors) { '; distinct kinds:' })"
        foreach ($e in $run.FirstErrors) { & $say "           $e" }
    }
    catch { }
    try {
        & $say "Warnings:  $($run.Warnings) WARN lines ($($run.UniqueWarnings) unique$(if ($run.LastWarnings.Count) { '; last 5 unique:' }))"
        foreach ($w in $run.LastWarnings) { & $say "           $w" }
    }
    catch { }
    try {
        $why = @()
        if ($run.Stall) { $why += "card stall evidence written ($($run.Stall) lines)" }
        if ($run.NoProgress) { $why += "$($run.NoProgress) lines of a fence with no progress" }
        & $say "Stall:     $(if ($why) { ($why -join ', ') + ': the card stopped answering' } else { 'no card stall evidence' })"
    }
    catch { }
    try {
        if ($from -and $to) {
            # From the run's start to $AfterMinutes after its end (an unclean restart after a stall is logged at the
            # next start, minutes later), but not past the start of the next run's log.
            $until = $to.AddMinutes($AfterMinutes)
            $span = "from the start to $AfterMinutes min after the end"
            try {
                $me = Get-Item -LiteralPath $LogPath
                $next = Get-ChildItem -LiteralPath $me.DirectoryName -Filter *.log -File -ErrorAction Stop |
                    Where-Object { $_.CreationTime -gt $me.CreationTime -and $_.FullName -ne $me.FullName } | Sort-Object CreationTime | Select-Object -First 1
                if ($next -and $next.CreationTime -lt $until) { $until = $next.CreationTime; $span = "from the start to the next run ($([int]($until - $to).TotalMinutes) min after the end)" }
            }
            catch { }
            # Graphics driver errors, a driver that stopped responding and recovered, and unclean restarts.
            $asks = @(
                @{ LogName = 'System'; ProviderName = 'nvlddmkm'; Level = @(1, 2, 3) },
                @{ LogName = 'System'; ProviderName = 'Display'; Id = 4101 },
                @{ LogName = 'System'; ProviderName = 'Microsoft-Windows-Kernel-Power'; Id = 41 },
                @{ LogName = 'System'; ProviderName = 'EventLog'; Id = 6008 })
            $ev = @(); $full = $false
            foreach ($a in $asks) {
                try {
                    $a.StartTime = $from; $a.EndTime = $until
                    $got = @(Get-WinEvent -FilterHashtable $a -MaxEvents 200 -ErrorAction Stop)
                    if ($got.Count -ge 200) { $full = $true }
                    $ev += $got
                }
                catch { }
            }
            if ($ev.Count) {
                $first = $ev | Sort-Object TimeCreated | Select-Object -First 1
                # The driver's own text (nvlddmkm, Display); the restarts are said in words.
                $text = @()
                if ($first.ProviderName -in @('nvlddmkm', 'Display')) {
                    $text = @($first.Properties | ForEach-Object { "$($_.Value)" } | Where-Object { $_ -and $_ -notmatch '^\\Device\\' -and $_ -notmatch '^(True|False)$' -and $_ -match '[A-Za-z]{3}' } | Select-Object -First 1)
                }
                elseif ($first.Id -eq 41) { $text = @('the PC restarted without shutting down cleanly') }
                elseif ($first.Id -eq 6008) { $text = @('the previous shutdown was unexpected') }
                # (A driver's text can name the program: no .exe names, no name= or pid=.)
                $clean = if ($text) { (($text[0] -replace '\S+\.exe\b', '<program>') -replace '(?i)\b(name|process|pid)=\S+', '$1=<left out>') -replace '\s+', ' ' } else { '' }
                $short = @{ 'nvlddmkm' = 'nvlddmkm'; 'Display' = 'Display'; 'Microsoft-Windows-Kernel-Power' = 'Kernel-Power'; 'EventLog' = 'EventLog' }
                $ids = ($ev | Group-Object ProviderName, Id | ForEach-Object { "$($short[$_.Group[0].ProviderName]) $($_.Group[0].Id) x$($_.Count)" }) -join ', '
                & $say "Driver:    $(if ($full) { '200 or more' } else { $ev.Count }) graphics driver errors or unclean restarts (System log) $span`: $ids; the first at $($first.TimeCreated.ToString('HH:mm:ss', $inv))$(if ($clean) { ": $clean" })"
            }
            else { & $say "Driver:    no graphics driver errors or unclean restarts (System log) $span" }
        }
    }
    catch { }
    if ($details) {
        $crash = Get-RunCrash $from $to $next.CreationTime
        foreach ($line in (Get-FailureLines $run $crash $build $prod $from $to)) { & $say $line }
    }
    return $out
}

function Invoke-Report {
    $games = @($GameDir, $env:VICTORY_GAME_DIR)
    try {
        $txt = Join-Path $repo 'game_dir.txt'
        if (Test-Path -LiteralPath $txt) { $games += "$(Get-Content -LiteralPath $txt -Encoding UTF8 -TotalCount 1)".Trim().Trim('"') }
    }
    catch { }
    $path = if ($Log) { $Log } else { Find-RunLog }
    # The game's folder the run had, from the log's first line (-Exe '...' or VICTORY_MENU_ARGS=play '...').
    try {
        if ($path) {
            $rd = New-Object IO.StreamReader((New-Object IO.FileStream($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]'ReadWrite, Delete')), [Text.Encoding]::UTF8)
            try { $l = $rd.ReadLine() } finally { $rd.Dispose() }
            $exeFromLog = Get-HeaderExePath $l
            if ($exeFromLog) { $games += [IO.Path]::GetDirectoryName($exeFromLog) }
        }
    }
    catch { }
    $games = @($games | Where-Object { "$_".Trim() } | Select-Object -Unique)
    $ctx = New-PrivacyContext $games $script:ExtraNames
    $game =$games | Where-Object { try { Test-Path -LiteralPath $_ } catch { $false } } | Select-Object -First 1
    # Cleaned first, then cut to length (a cut inside a path would hide it from the rules).
    $lines = @(Get-ReportLines $path "$game" | ForEach-Object {
            $p = Protect-Text $_ $ctx
            if ($p -match '^(Tail: |Launcher: |Library: |Pipeline warning: |Pipeline detail: )' -and $p.Length -gt 160) { $p.Substring(0,157) + '...' }
            elseif ($p -match '^(GPU fault: |Config: |Hitches: )' -and $p.Length -gt 240) { $p.Substring(0,237) + '...' }
            elseif ($p -and $p.StartsWith('           ') -and $p.Length -gt 120) { $p.Substring(0, 117) + '...' } else { $p }
        } | Where-Object { $null -ne $_ } | Select-Object -First 70)
    $lines | ForEach-Object { Write-Host $_ }
    if (-not $NoSave) {
        $text = ($lines -join "`r`n") + "`r`n"
        try {
            [IO.File]::WriteAllText((Join-Path $repo 'victory-report.txt'), $text, (New-Object Text.UTF8Encoding($false)))
            Write-Host ''
            Write-Host 'Written to victory-report.txt in this folder.'
        }
        catch { }
        try { Set-Clipboard -Value $text -ErrorAction Stop; Write-Host 'Also on the clipboard: paste it where you were asked for it.' } catch { }
    }
    return $lines
}

# ---- Self-test: names and paths come out --------------------------------------------------------------------

function Invoke-SelfTest {
    $bad = 0
    $user = if ($env:USERNAME) { $env:USERNAME } else { [Environment]::UserName }
    $pc = if ($env:COMPUTERNAME) { $env:COMPUTERNAME } else { [Environment]::MachineName }
    $fakeGame = 'E:\Some Games\My Copy (v1)'
    $ctx = New-PrivacyContext @($fakeGame) @('Jane Example')
    $cases = @(
        "C:\Users\$user\Desktop\Stuff\VIctory\target\release\victory.exe failed",
        "device lost on $pc at C:\Users\$($user.ToUpper())\AppData\Local\victory\cache",
        "loaded '$fakeGame\game_scarlett_master.exe' -Build release",
        "read $fakeGame\data\a b.rpf and '$fakeGame\data\a b.rpf'",
        "share \\$pc\d\folder\file.txt and $($pc.ToLower())",
        "owner Jane Example <jane.example@example.com> on \\?\C:\Users\$user\x.bin",
        "$env:USERPROFILE\victory-save-backups\7952987A and $env:LOCALAPPDATA\victory\logs\a.log",
        "unquoted C:\Program Files\Thing\Sub Dir\x.dll and D:\games\$user's\x",
        # (the review's cases: forward slashes, spaces in folder names, a surname after a space, UNC, doubled)
        'open D:/Games/My Copy/data/x64a.rpf failed',
        'open E:/Some Games/My Copy (v1)/update/update.rpf',
        'dir C:\Program Files (x86)\Steam\steamapps\common\Grand Theft\x.exe',
        "C:\Users\$user\OneDrive - Contoso Ltd\Desktop\VIctory\x.log",
        'could not open D:\Backups\Sam Placeholder',
        '\\NAS\share\Sam Stuff\file name.bin',
        'C:\x\a b c d.rpf',
        "C:\\Users\\$user\\x: not found",
        "$($env:USERPROFILE -replace '\\', '/')/Documents/Sam Placeholder/x.txt",
        'see https://example.org/page and file:///C:/Users/Sam Placeholder/x',
        # (the re-check's cases: an apostrophe inside a quoted path, paths without a drive, a folder named like a
        # known one with more after a space)
        "'D:\Games\Sam''s Saves\slot one.dat' refused",
        "'D:\Games\Sam's Saves\slot one.dat' refused",
        '"D:\Games\a "quoted" Saves\slot one.dat" refused',
        "\Device\HarddiskVolume3\Users\$user\Documents\Sam Stuff\x.dat",
        '\Users\Sam Stuff\x.dat and ..\Sam Stuff\x.dat',
        "$fakeGame Backup\other.rpf and $env:USERPROFILE Old\Sam Stuff\x.dat",
        'Tail: could not load "C:\Users\Sam Placeholder\Driver Cache\name.bin": driver refused',
        'Tail: cache file ..\Sam Placeholder\name.bin',
        "Tail: $repo\Sam Placeholder\name.bin",
        'Tail: /home/Sam Placeholder/Desktop/name.bin',
        'Tail: opening "Sam Placeholder/Driver Cache/name.bin"',
        'C:\x.txt: the message stays'
    )
    # Each word that must not come out, looked for on its own.
    $secret = @($user, $pc, 'Jane', 'jane.example', 'Desktop', 'Some Games', 'My Copy', 'Users\', 'Users/', 'AppData\',
        'victory-save-backups', 'Program Files', 'Files (x86)', 'Thing', ' b.rpf', 'a b', 'game_scarlett', 'x64a', 'update.rpf',
        'Steam', 'Grand Theft', 'Contoso', 'OneDrive', 'Placeholder', 'Sam ', "Sam'", 'name.bin', 'NAS', 'c d.rpf', 'Documents',
        'Saves', 'slot one', 'HarddiskVolume', 'x.dat', 'Backup', 'other.rpf', ' Old')
    foreach ($c in $cases) {
        $o = Protect-Text $c $ctx
        $leaks = @($secret | Where-Object { $o -and $o.IndexOf($_, [StringComparison]::OrdinalIgnoreCase) -ge 0 })
        if ($null -eq $o -or $leaks.Count) { $bad++; Write-Host "LEAK [$($leaks -join ', ')]: $o" } else { Write-Host "ok: $o" }
    }
    # The whole report on a made-up log whose lines hold the names and paths.
    $dir = Join-Path ([IO.Path]::GetTempPath()) ("victory-report-test-" + [guid]::NewGuid().ToString('N'))
    try {
        New-Item -ItemType Directory -Force $dir | Out-Null
        $logPath = Join-Path $dir 'victory-nvidia-test.log'
        $t = [datetime]::UtcNow.AddMinutes(-3)
        $st = { param($s) $t.AddSeconds($s).ToString('yyyy-MM-ddTHH:mm:ss.ffffff', $inv) + 'Z' }
        $rows = @("# console=series-s build=release preload=False switches: VICTORY_DLSS=1 VICTORY_DLSS_MODE=quality VICTORY_FRAMEGEN=1 VICTORY_MENU_ARGS=-Exe '$fakeGame\game_scarlett_master.exe' -Build release VICTORY_MENU_FILE=C:\Users\$user\Desktop\VIctory\victory-settings.txt")
        $rows += "$(& $st 1)  INFO victory_gpu::streamline: Streamline loaded (manual hooking, no downloads) library=C:\Users\$user\Desktop\VIctory\sl.interposer.dll adapter=`"Test Card`" dlss=true"
        # (A long line whose path crosses the cut at 120 characters.)
        $rows += "$(& $st 2) ERROR victory_gpu::device: the cache could not be opened after several tries, then gave up opening D:\Backups\Sam Placeholder\OneDrive - Contoso Ltd\file name.bin for $pc"
        $rows += "$(& $st 2) ERROR victory_gpu::device: could not open C:\Users\$user\AppData\Local\victory\cache\x.bin on $pc"
        $rows += "$(& $st 3) ERROR victory_hle::files: '$fakeGame\data\a b.rpf' refused for Jane Example"
        $rows += "$(& $st 10)  INFO victory_gpu::host: 60.0 fps, 16.6 ms/frame (1.0 preparing: copies 0.0 ms 0.0 MB, textures 0.0 ms 0.0 MB; 0.0 on the GPU; 0.0 copying back 0.0 MB), 3500 draws/frame, dropped 2 without a host pipeline (0 being made) and 0 indirect (0 of all these left out on purpose: x)"
        $sample = $rows[-1]
        $rows += $sample.Replace((& $st 10), (& $st 20)).Replace('0 being made', '7 being made').Replace('0 indirect', '9 indirect')
        $rows += $sample.Replace((& $st 10), (& $st 30)).Replace('0 being made', '3 being made').Replace('0 indirect', '9 indirect')
        $rows += "$(& $st 30)  INFO victory_gpu::host: dropped 8.1/frame without a host pipeline: test for Jane Example"
        $rows += "$(& $st 30)  INFO victory_gpu::pipeline::library: host pipeline library loaded bytes=123"
        $rows += "$(& $st 30)  WARN victory_gpu::pipeline::host: no host pipeline: test for Jane Example"
        for ($s = 11; $s -lt 40; $s++) { $rows += "$(& $st $s)  INFO victory_gpu::frame_times: frame times: 60 frames, median 16.6 ms, p95 17.0, p99 18.0, longest 55.0; 1 over 50 ms, 0 over 100 ms" }
        $rows += "$(& $st 41)  WARN victory_gpu::pipeline::host: host pipeline refused error=Not enough memory resources are available to complete this operation. (0x8007000E)"
        $rows += "$(& $st 42)  WARN victory_gpu::streamline: DLSS: slEvaluateFeature warns the card's memory is past its budget (39)"
        $rows += "$(& $st 43) ERROR victory_gpu::host::stall: card stall evidence: no present called yet"
        [IO.File]::WriteAllLines($logPath, $rows)
        $script:Log = $logPath; $script:GameDir = $fakeGame; $script:NoSave = $true; $script:ExtraNames = @('Jane Example')
        $savedName = $env:VICTORY_GAME_DIR; $env:VICTORY_GAME_DIR = ''
        $ctxNames = (New-PrivacyContext @() @()).Names
        $report = @(Invoke-Report)
        $env:VICTORY_GAME_DIR = $savedName
        $all = $report -join "`n"
        $need = @('Xiaohu run report', '0 / 7 / 3', 'indirect: median 9', 'Library:   host pipeline library loaded', 'Pipeline warning: no host pipeline: test', 'Pipeline detail: dropped 8.1/frame', '4 ERROR lines', 'Stall:     card stall evidence', '1 pipelines refused', 'past its budget in 1 s', 'Frames:', 'E:\<game folder>', 'D:\<path>')
        foreach ($n in $need) { if ($all.IndexOf($n) -lt 0) { $bad++; Write-Host "MISSING in the report: $n" } }
        foreach ($n in @($ctxNames + $secret)) {
            if ($all.IndexOf($n, [StringComparison]::OrdinalIgnoreCase) -ge 0) { $bad++; Write-Host "LEAK in the report: $n" }
        }
        $none = @{ Records = @(); Status = '' }
        $run = Read-RunLog $logPath
        $app = Read-CrashRecord 'Application Error' '<Event><EventData><Data Name="AppName">victory.exe</Data><Data Name="ModuleName">C:\Users\Sam Placeholder\Driver Cache\amdxc64.dll</Data><Data Name="ExceptionCode">c0000005</Data><Data Name="FaultingOffset">00000abc</Data></EventData></Event>'
        $werXml = '<Event><EventData><Data Name="EventName">APPCRASH</Data><Data Name="P1">victory.exe</Data><Data Name="P4">amdxc64.dll</Data><Data Name="P7">c0000005</Data><Data Name="P8">00000abc</Data></EventData></Event>'
        $wer = Read-CrashRecord 'Windows Error Reporting' $werXml
        foreach ($record in @($app,$wer)) {
            if ($record.Module -ne 'amdxc64.dll' -or $record.Code -ne '0xC0000005' -or $record.Offset -ne '0x00000ABC') { throw 'crash signature mismatch' }
        }
        if (Read-CrashRecord 'Windows Error Reporting' ($werXml.Replace('victory.exe','other.exe'))) { throw 'unrelated WER signature included' }
        $failed = @(Get-FailureLines $run @{Records=@($wer,$app)} 'release' '' )
        if ($failed -notcontains "Verdict:   the shader compiler of the card's driver crashed (amdxc64.dll)") { throw 'compiler verdict missing' }
        if ($failed.Count -gt 30 -or @($failed -like 'Tail:*').Count -ne 12) { throw 'failure section length' }
        $run.ExitCode = '0'
        if (@(Get-FailureLines $run $none 'release' '').Count) { throw 'successful world run expanded' }
        $run.ExitCode = $null; $run.World = $null; $run.Closed = $true
        if ((Get-FailureLines $run $none 'release' '') -notcontains 'Verdict:   closed by the user') { throw 'user close verdict missing' }
        $run.Closed = $false
        $run.Tail.Enqueue('Error: allocation failed (0x8007000E)')
        if ((Get-FailureLines $run $none 'release' '') -notcontains 'Verdict:   ran out of memory (0x8007000E)') { throw 'OOM verdict missing' }
        # Old logs have no footer. A world run with earlier errors and a normal ending stays short.
        $run.World = $t; $run.Tail.Clear(); $run.Tail.Enqueue('title suspended; ending the title')
        if (@(Get-FailureLines $run $none 'release' '').Count) { throw 'old healthy world run expanded' }
        $rows = @('# console=series-s build=release card8=off switches: VICTORY_AMD_SIZE_HANDLE=1')
        $milestones = @('victory_gpu::host: host device on test adapter=Demo Radeon own_memory_mb=8192',
            'victory_gpu::host: host shader model model=6.7 runtime=None',
            'victory_gpu::pipeline: shader translated stage="compute"', 'victory_gpu::pipeline::host: host pipeline shaders=[compute abc]',
            'victory_gpu::queue: frame presented (since the last line: draws and dispatches, and those run on the host) frame=1')
        for ($stage = 1; $stage -le 6; $stage++) {
            [IO.File]::WriteAllLines($logPath, $rows)
            $run = Read-RunLog $logPath
            if ($run.Stage -ne $stage) { throw "startup stage $stage missed" }
            if ($stage -lt 6) { $rows += "$(& $st $stage) INFO $($milestones[$stage - 1])" }
        }
        if ($run.HostCard -ne 'Demo Radeon' -or $run.Model -ne '6.7') { throw 'device facts missing' }
        # An empty test distribution with a logged feature rejection, independent of the host's Windows version.
        $failure = & {
            $repo = $dir; $run.Rejected = $true
            Get-FailureLines $run $none 'release' 'Windows 10 Pro'
        }
        if ($failure -notcontains "Verdict:   Windows 10 without Microsoft's newer Direct3D 12 runtime: double-click Get-D3D12.cmd") { throw 'runtime verdict missing' }
        $image = 'victory-image-b99f876b74d4a77f-p01234567.dll'
        $otherImage = $image.Replace('-p01234567','')
        $header = '# console=series-s switches: VICTORY_FRAMEGEN=0 VICTORY_DLSS=1'
        $opening = @($header, "$(& $st 0) INFO test: starting")
        $before = @(1..12 | ForEach-Object { "$(& $st 15) INFO test: before $_" })
        $head = "VIctory: unhandled exception 0x80000003 at C:\Synthetic Folder\$image+0x123"
        $block = @("$head [read C:\Users\Private Example\Foo Bar\hidden.bin]", '  rax 0x111', '  r8 0x222')
        $block += @(0..9 | ForEach-Object { "  #$_  D:\Test Modules\frame$_.dll+0xabc" })
        $block += '  title said: private title text', 'private continuation', '# victory exit code: 1'
        [IO.File]::WriteAllLines($logPath, ($opening + 'VIctory: host GPU failure: earlier' + $before + $block))
        $run = Read-RunLog $logPath
        $lines = @(Get-FailureLines $run $none 'release' '' | ForEach-Object { Protect-Text $_ $ctx })
        $frames = (0..7 | ForEach-Object { "frame$_.dll+0xabc" }) -join ' < '
        if ($lines -notcontains "Frames:    $frames" -or $lines -notcontains "Layer:     0x80000003 at $image+0x123 [read C:\<path>]") { throw 'exception, frames or private detail' }
        if (($lines -join ' ') -match 'Private Example|hidden.bin|frame8|title text|continuation|rax|0x222|Synthetic Folder|earlier') { throw 'unexpected crash-block content' }
        if ((@($lines -like 'Tail:*') -join '|') -ne (($before | ForEach-Object { "Tail: $_" }) -join '|')) { throw 'tail before crash block' }
        if ($lines -notcontains 'Switches: VICTORY_READ_BOUNCE=unset VICTORY_COMPILER_GUARD=unset VICTORY_AMD_SIZE_HANDLE=unset VICTORY_LIST_TWINS_MOVED=unset VICTORY_DLSS=1 VICTORY_FRAMEGEN=0') { throw 'run switches mismatch' }
        $neutral = 'Verdict:   the game stopped at an early breakpoint (cause unknown)'
        if ($lines -notcontains $neutral) { throw 'unknown offset verdict' }
        $run.Layer = Read-LayerNote ($head.Replace('+0x123','+0x2219650')) $run.Layer.At
        if ((Get-FailureLines $run $none) -notcontains $neutral) { throw 'Series S verdict before first frame' }
        $run.Stage = 6
        if (-not ((Get-FailureLines $run $none) -like 'Verdict:*Series S with DLAA*VICTORY_MENU_DLSS=quality*')) { throw 'Series S first frame verdict' }
        $run.Header = $header.Replace('series-s','series-x')
        if ((Get-FailureLines $run $none) -notcontains $neutral) { throw 'Series X verdict' }
        $run.Layer = Read-LayerNote ($head.Replace('+0x123','+0x00022106e0')) $run.Layer.At
        if (-not ((Get-FailureLines $run $none) -like 'Verdict:*own start-up check*Windows 10*')) { throw 'large read verdict' }
        $run.Header += ' VICTORY_READ_BOUNCE=1'
        if (-not ((Get-FailureLines $run $none) -like 'Verdict:*although the read bounce was on')) { throw 'bounce verdict' }
        $run.Layer.At = $run.First.AddSeconds(16)
        if ((Get-FailureLines $run $none) -like 'Verdict:*own start-up check*') { throw 'late breakpoint called early' }
        $foreignVerdict = "Verdict:   this crash record is from another build of the program, not from this folder's victory.exe"
        $run.Layer.Module = $otherImage
        if ((Get-FailureLines $run $none) -notcontains $foreignVerdict) { throw 'foreign layer verdict' }
        $run.Layer.Module = 'example.dll'
        Add-LayerFrame $run.Layer "  #9  $otherImage+0x123"
        if ((Get-FailureLines $run $none) -notcontains $foreignVerdict) { throw 'foreign image in stack' }
        $run.Layer = $null
        $foreignEvent = Read-CrashRecord 'Windows Error Reporting' ($werXml.Replace('amdxc64.dll',$otherImage))
        if ((Get-FailureLines $run @{Records=@($app,$foreignEvent)}) -notcontains $foreignVerdict) { throw 'foreign WER verdict' }
        foreach ($module in 'nvwgf2umx.dll','amdxc64.dll','example.dll') {
            $run.Layer = Read-LayerNote "VIctory: unhandled exception 0xc0000005 at $module+0x123 (read 0x0: nothing mapped there)" $t
            $verdict = @((Get-FailureLines $run $none) -like 'Verdict:*')
            if ($verdict.Count -ne 1 -or $verdict[0] -notlike "*$module*" -or $verdict[0] -notmatch 'driver crashed|access violation') { throw "external module verdict: $module" }
        }
        # Exercise normal fallback selection through VICTORY_HOME without touching any installed log.
        $savedHome = $env:VICTORY_HOME
        try {
            $env:VICTORY_HOME = $dir
            $crashDir = New-Item -ItemType Directory -Path (Join-Path $dir 'data\7952987A') -Force
            $history = Join-Path $crashDir.FullName 'crashes.log'
            $epoch = [DateTimeOffset]::FromUnixTimeSeconds(1800000000).UtcDateTime
            $gpu = 'VIctory: host GPU failure: ' + ('x' * 400)
            $entries = @('unix time 1799999999, process 1', $head,
                'unix time 1800000000, process 2', $head,
                'unix time 1800000130, process 3', $gpu, '  #0  stale.dll+0xabc',
                'unix time 1800000131, process 4', $head)
            [IO.File]::WriteAllLines($history, $entries)
            $run.Layer = $null
            $lines = @(Get-FailureLines $run $none 'release' '' $epoch $epoch.AddSeconds(10) | ForEach-Object { Protect-Text $_ $ctx })
            $gpuLine = @($lines -like 'Layer:*host GPU failure*')
            if ($gpuLine.Count -ne 1 -or $gpuLine[0].Length -ne 300 -or $lines -like 'Frames:*') { throw 'GPU note at inclusive upper bound' }
            $run.Layer = Read-LayerNote $head $t
            if ((Get-FailureLines $run $none 'release' '' $epoch $epoch.AddSeconds(10)) -like 'Layer:*host GPU failure*') { throw 'history replaced play-log note' }
            [IO.File]::WriteAllLines($history, @($entries[0,1,7,8]))
            if (Find-LayerNote $epoch $epoch.AddSeconds(10)) { throw 'out-of-window history entry' }
            [IO.File]::WriteAllLines($history, @('unix time 1800000000, process 2') + $block)
            $note = Find-LayerNote $epoch $epoch
            if ($note.At -ne $epoch -or ($note.Frames -join ' < ') -ne $frames) { throw 'history frames or inclusive lower bound' }
        } finally { $env:VICTORY_HOME = $savedHome }
        $window = & {
            $runEnd = $t.AddMinutes(5); $followingRun = $runEnd.AddMinutes(1)
            function Get-WinEvent($FilterHashtable) {
                if ($FilterHashtable.StartTime -ne $runEnd.AddMinutes(-3) -or $FilterHashtable.EndTime -ne $followingRun.AddTicks(-1)) { throw 'wrong lookup window' }
                foreach ($xmlText in @($werXml.Replace('victory.exe','other.exe'),$werXml,$werXml.Replace('amdxc64.dll','older.dll'))) {
                    $event = [pscustomobject]@{ ProviderName = 'Windows Error Reporting'; XmlText = $xmlText }
                    $event | Add-Member ScriptMethod ToXml { $this.XmlText }
                    $event
                }
            }
            Get-RunCrash $t $runEnd $followingRun
        }
        if ($window.Records.Count -ne 1 -or $window.Records[0].Module -ne 'amdxc64.dll') { throw 'crash record correlation failed' }
        $denied = & {
            function Get-WinEvent { throw [UnauthorizedAccessException]::new('test') }
            Get-RunCrash $t $t $null
        }
        if ($denied.Status -ne 'access denied') { throw 'Application log denial not reported' }
        if ($report.Count -gt 70 -or @($report -like 'Tail:*' | Where-Object Length -gt 160).Count) { throw 'report length exceeded' }

        # Extended v2.3 diagnostics & privacy self-test: startup header, health 10s, long_frames attribution,
        # CPU background steal, FG selection/Reflex/1X fallback/drops, RT BLAS/evictions/backlog, deduplicated last 5 warnings, and DRED/TDR.
        $extRows = @(
            "$(& $st 0)  INFO victory::startup: version=0.1.0 git_rev=v2.3-test profile=release console=series-s dlss_asked=true dlss_avail=true dlss_mode=performance fg_dlss=true fg_fsr=false fg_vfg=false victory build and launch profile",
            "$(& $st 1)  INFO victory_gpu::startup: startup hardware: adapter=`"NVIDIA GeForce RTX 4070`" vendor=0x10de device=0x2786 driver=32.0.16.1088 vram_mb=12282 dxgi_budget_mb=11242 dxgi_used_mb=72 ram_total_mb=31850 ram_avail_mb=18000 commit_limit_mb=70000 threads=16 shader_cache_key=0123456789abcdef pipeline_lib=loaded (30 MB)",
            "$(& $st 1)  INFO victory_gpu::startup: startup switches (paths redacted): VICTORY_HW_RT=1 VICTORY_HW_RT_BLAS=1 VICTORY_STREAM_BOUND=1 VICTORY_HOME=<path> | effective: hw_rt=1 bvh_miss=1 thin=1 stream_bound=1 long_frame_lines=1 dred=light",
            "$(& $st 2)  INFO victory_gpu::streamline: FG selection: requested=auto chosen=DLSS-G reason=dlss_g_supported",
            "$(& $st 2)  INFO victory_gpu::streamline: Streamline FG/Reflex device state: dlss_g_ready=true reflex_active=true pcl_active=true reflex_code=0",
            "$(& $st 3)  WARN victory_gpu::streamline: DLSS Frame Generation: slDLSSGSetOptions failed; FG fell back to 1X OUT code=3 result=eErrorInvalidParameter",
            "$(& $st 4)  INFO victory_gpu::hwrt: hardware DXR 1.1 RT manager initialized (VICTORY_HW_RT=1)",
            "$(& $st 10)  INFO victory_gpu::host: 40.0 fps, 25.0 ms/frame (10.0 preparing: copies 4.0 ms 2.0 MB, textures 1.0 ms 1.0 MB; 2.0 on the GPU; 1.0 copying back 1.0 MB), 4500 draws/frame, dropped 1 without a host pipeline (0 being made) and 2 indirect (0 of all these left out on purpose: x)",
            "$(& $st 12)  INFO victory_gpu::frame_times: frame times: 40 frames, median 24.5 ms, p95 29.0, p99 42.0, longest 1860.1; 1 over 50 ms, 1 over 100 ms",
            "$(& $st 12)  INFO victory_gpu::host::long_frames: CPU over 1.002 s wall: process 5.453 CPU-s, system idle 0.078/16.250 CPU-s, 12 list workers 2.109 CPU-s; 0 long frames capped",
            "$(& $st 12)  INFO victory_gpu::host::long_frames: long frame 1860.1 ms: 4750 draws; preparing 22.0 ms (copies 6.6, textures 0.0, refresh 5.6, lists_steps 8.8, descriptor records/sweep 0.2, submit_lock 0.0); title_wait 1821.3, waiting_for_lists 10.2, queue_wait 0.0; remap settles 0.0, card waits 0.0, relay landing 4.4, estimated card queued 26.7, present 20.1 (dxgi 20.0, streamline 0.1); 0 pipeline waits 0.0 ms, MakeResident 30.7 ms, page_faults +1200, avail_ram 288 MB, proc_ram 8200 MB, sys_idle 0.1/16.0 cores (bg_steal 10.7), foreground true",
            "$(& $st 15)  INFO victory_gpu::health: health 10s: frames=400 median=24.5 ms p95=29.0 p99=42.0 max=1860.1 (>33ms: 15 [33-50ms: 14], >50ms: 1, >100ms: 1); ram_ws=7800 MB (peak 8400) ram_priv=9100 MB avail_ram=6000 MB (min 288) page_faults=+25000 (total 9000000); vram=8800/11242 MB; unsized_win=12 (48 MB); MakeResident=4500 (1820.5 ms, max 43.1 ms); shaders=1200 warm / 4 cold; pipelines=3100 lib / 12 made (loaded); fg_drops=7 (untagged=1); cpu_idle_min=0.1/16.2 cores (bg_steal_max=10.7)",
            "$(& $st 16)  INFO victory_gpu::hwrt: hardware RT BLAS memory: budget 1024 MB, live 612 MB (850 BLAS), pinned 12 MB; evicted 42 (96 MB), 0 evicted now",
            "$(& $st 16)  INFO victory_gpu::hwrt: hardware RT budget (per frame 32 builds+rehydrates / 32 MB inputs, 64 refits): deferred builds 10, rehydrates 5, refits 18; per frame at most 32 given, 8 deferred; at most 20 waiting, 3 now; frames with a backlog 14; chunks 0; past the budget (postbuild/copy) 0",
            "$(& $st 17)  WARN victory_gpu::streamline::fsr: FSR 3 frame generation: C:\Users\$user\Desktop\VIctory\amd-sdk\FidelityFX\bin\amd_fidelityfx_framegeneration_dx12.dll is missing; it stays off folder=C:\Users\$user\Desktop\VIctory\amd-sdk\FidelityFX\bin"
        )
        # 25 noisy repeated warnings + 4 distinct warnings (verify deduplication keeps last 5 unique and scrubs paths).
        for ($i = 1; $i -le 25; $i++) { $extRows += "$(& $st 18)  WARN victory_gpu::draw: noisy warning $i" }
        $wi = 0
        foreach ($w in 'alpha','beta','gamma','delta') { $wi++; $extRows += "$(& $st (19 + $wi))  WARN victory_gpu::test: unique $w warn for Jane Example at D:\Backups\Sam Placeholder\f$wi.bin" }
        $extRows += "$(& $st 25) ERROR victory_gpu::host: host GPU device removed after a submission of 4 lists; device removed: DXGI_ERROR_DEVICE_HUNG (0x887A0006): hung; DRED device state hung (1); page fault at 0xdeadbeef; a list stopped at command 12 of 40 (op 5) of `"list0`"; last submission: 4 lists (frame 99)"
        [IO.File]::WriteAllLines($logPath, $extRows)
        $script:Log = $logPath; $script:GameDir = $fakeGame; $script:NoSave = $true; $script:ExtraNames = @('Jane Example')
        $extReport = @(Invoke-Report)
        $extAll = $extReport -join "`n"
        $extNeed = @(
            'log build v2.3-test (release)',
            'DXGI budget 11242 MB',
            'Config:    hw_rt=1',
            '33-50ms: 14 (>33ms: 15)',
            'title_wait 1821',
            'avail_ram 288MB',
            'max bg steal 10.',
            'DLSS-G (requested=auto, reason=dlss_g_supported)',
            'Reflex=on PCL=on',
            '1X fallback: code 3 (eErrorInvalidParameter)',
            'gen-frame drops=7 (untagged=1)',
            'key=0123456789abcdef',
            'shaders=1200 warm/4 cold',
            'RAM peak 8400 MB / settled 7800 MB',
            'min avail 288 MB',
            'unsized windows peak 12 (48 MB)',
            'STREAM_BOUND=1',
            'MakeResident 4500 (1820.5 ms, max 43.1 ms)',
            'RayTrace:  DXR 1.1 active; BLAS live 850 (612/1024 MB); evicted 42 (96 MB); backlog: refits deferred 18',
            'Warnings:  31 WARN lines (7 unique; last 5 unique:)',
            '25x victory_gpu::draw: noisy warning',
            'GPU fault: reason: DXGI_ERROR_DEVICE_HUNG (0x887A0006)',
            'Verdict:   GPU device hung / TDR (DXGI_ERROR_DEVICE_HUNG 0x887A0006)'
        )
        foreach ($n in $extNeed) { if ($extAll.IndexOf($n) -lt 0) { $bad++; Write-Host "MISSING in extended report: $n" } }
        foreach ($n in @($ctxNames + $secret)) {
            if ($extAll.IndexOf($n, [StringComparison]::OrdinalIgnoreCase) -ge 0) { $bad++; Write-Host "LEAK in extended report: $n" }
        }
        if ($extReport.Count -gt 70) { throw "extended report length exceeded ($($extReport.Count))" }

        # Dual-GPU AMD iGPU + NVIDIA dGPU atomic selection test (Ryzen 9 9955HX3D + RTX 5090 Laptop 24 GB).
        . (Join-Path $PSScriptRoot 'launch-checks.ps1')
        $dualLaptop = @(
            [pscustomobject]@{ Name = 'AMD Radeon(TM) 610M'; DedicatedMB = [int64]2048; DriverVersion = '32.0.21045.29003'; HasMonitor = $true },
            [pscustomobject]@{ Name = 'NVIDIA GeForce RTX 5090 Laptop GPU'; DedicatedMB = [int64]24463; DriverVersion = '32.0.15.7283'; HasMonitor = $false }
        )
        $picked = Select-BestCard $dualLaptop '' 0
        if (-not $picked -or $picked.Name -ne 'NVIDIA GeForce RTX 5090 Laptop GPU' -or $picked.DedicatedMB -ne 24463 -or $picked.DriverVersion -ne '32.0.15.7283' -or $picked.IsIntegrated) {
            throw "dual-GPU laptop selected wrong card: $($picked | ConvertTo-Json -Compress)"
        }
        if (Test-CardWithoutDlss $picked.Name) { throw 'RTX 5090 Laptop mistakenly flagged as no-DLSS' }
        $pickedNamed = Select-BestCard $dualLaptop '610M' 0
        if (-not $pickedNamed -or $pickedNamed.Name -ne 'AMD Radeon(TM) 610M' -or $pickedNamed.DedicatedMB -ne 2048 -or $pickedNamed.DriverVersion -ne '32.0.21045.29003') {
            throw 'VICTORY_ADAPTER override mixed card fields'
        }
        # Capped 32-bit DWORD (-1) on NVIDIA dGPU with nvidia-smi fallback must beat 512 MB iGPU.
        $cappedLaptop = @(
            [pscustomobject]@{ Name = 'AMD Radeon(TM) 610M'; DedicatedMB = [int64]512; DriverVersion = '32.0.21045.29003'; HasMonitor = $true },
            [pscustomobject]@{ Name = 'NVIDIA GeForce RTX 5090 Laptop GPU'; DedicatedMB = [int64]-1; DriverVersion = '32.0.15.7283'; HasMonitor = $false }
        )
        $pickedSmi = Select-BestCard $cappedLaptop '' 24463
        if (-not $pickedSmi -or $pickedSmi.Name -ne 'NVIDIA GeForce RTX 5090 Laptop GPU' -or $pickedSmi.DedicatedMB -ne 24463) {
            throw 'capped DWORD NVIDIA dGPU with nvidia-smi fallback failed'
        }
        # Desktop dual-dGPU preserves monitor preference (RTX 5070 with monitor beats RTX 5060 Ti without monitor).
        $desktopDual = @(
            [pscustomobject]@{ Name = 'NVIDIA GeForce RTX 5070'; DedicatedMB = [int64]12288; DriverVersion = '32.0.15.7283'; HasMonitor = $true },
            [pscustomobject]@{ Name = 'NVIDIA GeForce RTX 5060 Ti'; DedicatedMB = [int64]16384; DriverVersion = '32.0.15.7283'; HasMonitor = $false }
        )
        if ((Select-BestCard $desktopDual '' 0).Name -ne 'NVIDIA GeForce RTX 5070') { throw 'desktop dual-dGPU monitor rule broke' }
        # APU-only handheld/laptop still resolves its Radeon 780M cleanly.
        $apuOnly = @([pscustomobject]@{ Name = 'AMD Radeon(TM) 780M'; DedicatedMB = [int64]4096; DriverVersion = '32.0.21045.29003'; HasMonitor = $true })
        if ((Select-BestCard $apuOnly '' 0).Name -ne 'AMD Radeon(TM) 780M') { throw 'APU-only selection broke' }

        # Synthetic 105-min dual-GPU victory-nvidia-play-*.log fixture (VICTORY_LOG=warn, Turkish 0x8007000E,
        # VICTORY_MENU_ARGS containing --set 'VICTORY_DLSS=1', and NVIDIA files stored in VICTORY_HOME).
        $playLog = Join-Path $dir 'victory-nvidia-play-20261205-013845-28292.log'
        $pStart = [datetime]::Parse('2026-12-05T01:38:45.000000Z', $inv, [Globalization.DateTimeStyles]'AdjustToUniversal,AssumeUniversal')
        $pst = { param($sec) $pStart.AddSeconds($sec).ToString('yyyy-MM-ddTHH:mm:ss.ffffff', $inv) + 'Z' }
        $trOom = "Bu i$([char]0x015F)lemi tamamlamak i$([char]0x00E7)in yeterli bellek kayna$([char]0x011F)$([char]0x0131) yok. (0x8007000E)"
        $savedHome2 = $env:VICTORY_HOME
        $savedSl2 = $env:VICTORY_STREAMLINE_DIR
        try {
            $env:VICTORY_HOME = $dir
            $env:VICTORY_STREAMLINE_DIR = ''
            $fakeSl = Join-Path $dir 'nvidia-sdk\Streamline\bin\x64'
            New-Item -ItemType Directory -Force $fakeSl | Out-Null
            foreach ($f in 'sl.interposer.dll','sl.common.dll','sl.dlss.dll','sl.dlss_g.dll','sl.reflex.dll','sl.pcl.dll','nvngx_dlss.dll','nvngx_dlssg.dll') {
                [IO.File]::WriteAllText((Join-Path $fakeSl $f), 'x')
            }
            $playRows = @(
                "# console=series-x build=release switches: VICTORY_DLSS=1 VICTORY_DLSS_MODE=quality VICTORY_FRAMEGEN=0 VICTORY_LOG=warn VICTORY_MENU_ARGS=play '$fakeGame\game_scarlett_master.exe' --res '1440' --dlss 'quality' --fg-type 'auto' --fps 1000 --set 'VICTORY_DLSS=1' --set 'VICTORY_FRAMEGEN=0' VICTORY_MENU_CONSOLE=series-x VICTORY_MENU_DLSS=quality VICTORY_MENU_FPS=1000 VICTORY_MENU_FRAMEGEN=0 VICTORY_MENU_RES=1440 VICTORY_STREAMLINE_DIR=$fakeSl",
                "$(& $pst 43) ERROR streamline: [02-39-28][streamline][error][tid:36152][42s:681ms:197us]commonInterface.cpp:559[slEvaluateFeature] feature failed",
                "$(& $pst 3300)  WARN victory_gpu::pipeline::host: host pipeline refused error=$trOom shaders=[compute 7f61193d2c0e5f22]",
                "$(& $pst 6333)  WARN victory_gpu::draw: textures picked by index: the card has no room for more; they wait",
                "$(& $pst 6338)  WARN victory_gpu::draw: a texture picked by index changed after its upload with nothing to tell of it: uploaded again",
                "$(& $pst 6343)  WARN victory_gpu::texture: prelude upload left out: the host wrote the texture after the list that samples it was recorded"
            )
            [IO.File]::WriteAllLines($playLog, $playRows, (New-Object Text.UTF8Encoding($false)))
            $playRun = Read-RunLog $playLog
            if ($playRun.InfoLines -ne 0 -or $playRun.WarnLines -ne 4 -or $playRun.Errors -ne 1) { throw '105-min play log counts wrong' }
            if ($playRun.Oom -ne 1) { throw 'non-English Turkish 0x8007000E not counted' }
            if ($playRun.Stage -ne 6) { throw "105-min play log stage expected 6, got $($playRun.Stage)" }
            if ($playRun.ExeArg -ne "$fakeGame\game_scarlett_master.exe") { throw "victory play ExeArg missed: $($playRun.ExeArg)" }
            $playMode = Get-ModeText $playRun.Header
            if ($playMode -notlike '*Series X 1440, DLSS quality, no frame generation, no frame cap*') { throw "victory play Mode corrupted by VICTORY_MENU_ARGS: $playMode" }
            $playFail = @(Get-FailureLines $playRun $none 'release' 'Windows 11 Pro' $pStart ($pStart.AddSeconds(6343)))
            if (-not ($playFail -like 'Last step: rendering (INFO lines suppressed*')) { throw "105-min play log Last step wrong: $($playFail -join ' | ')" }
            if (-not ($playFail -like 'Files now: D3D12Core.dll not needed (Windows 11) | NVIDIA 8/8 files*')) { throw "victory play Files now missed VICTORY_HOME Streamline or Win11 D3D12: $($playFail -join ' | ')" }
            if (-not ($playFail -like 'Switches: *VICTORY_DLSS=1 VICTORY_FRAMEGEN=0*')) { throw 'victory play Switches wrong' }
            # Full Invoke-Report run with empty $GameDir to verify privacy extraction from VICTORY_MENU_ARGS=play '...'
            $script:Log = $playLog; $script:GameDir = ''; $script:NoSave = $true
            $playRep = @(Invoke-Report)
            $playAll = $playRep -join "`n"
            foreach ($needPlay in @('105 min', 'Series X 1440, DLSS quality, no frame generation, no frame cap', 'World:     not measurable (0 INFO lines in log', '1 pipelines refused for want of memory (0x8007000E)', 'NVIDIA 8/8 files')) {
                if ($playAll.IndexOf($needPlay) -lt 0) { throw "105-min play report missing: $needPlay" }
            }
            foreach ($n in @($ctxNames + ($secret | Where-Object { $_ -ne 'Thing' }))) {
                if ($playAll.IndexOf($n, [StringComparison]::OrdinalIgnoreCase) -ge 0) { throw "LEAK in 105-min play report: $n" }
            }
        } finally {
            $env:VICTORY_HOME = $savedHome2
            $env:VICTORY_STREAMLINE_DIR = $savedSl2
        }
    }
    catch { $bad++; Write-Host "self-test failed: $($_.Exception.Message)" }
    finally { try { Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue } catch { } }
    # The version in a copy from the zip (no clone, no docs folder): HOW-TO-RUN.md's third line, else FORK.md.
    $zip = Join-Path ([IO.Path]::GetTempPath()) ("victory-report-zip-" + [guid]::NewGuid().ToString('N'))
    try {
        foreach ($k in 'how', 'fork', 'none') { New-Item -ItemType Directory -Force (Join-Path $zip $k) | Out-Null }
        [IO.File]::WriteAllLines((Join-Path $zip 'how\HOW-TO-RUN.md'), @('# How to run it', '', 'This folder is **Some Name, stable v1.7** (1 Dec 2026), for testing.'))
        [IO.File]::WriteAllLines((Join-Path $zip 'fork\FORK.md'), @('# Some Name', '', '## What it changes (stable v1.7.1, 2 Dec 2026)', 'text'))
        $want = @{ how = 'stable v1.7 (1 Dec 2026)'; fork = 'stable v1.7.1 (2 Dec 2026)'; none = '' }
        foreach ($k in $want.Keys) {
            $got = Get-ForkVersion (Join-Path $zip $k)
            if ($got -ne $want[$k]) { $bad++; Write-Host "version in a '$k' copy: '$got', wanted '$($want[$k])'" } else { Write-Host "ok: version in a '$k' copy: '$got'" }
        }
    }
    catch { $bad++; Write-Host "version test failed: $($_.Exception.Message)" }
    finally { try { Remove-Item -LiteralPath $zip -Recurse -Force -ErrorAction SilentlyContinue } catch { } }
    if ($bad) { Write-Host "self-test: $bad FAILED"; exit 1 }
    Write-Host 'self-test: ok'
    exit 0
}

if ($SelfTest) { Invoke-SelfTest }
try { $null = Invoke-Report } catch { Write-Host 'The report could not be made.' }
exit 0
