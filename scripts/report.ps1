# REPORT.cmd and PLAY_FRAMEGEN.cmd report show this report, save victory-report.txt and copy it to the clipboard.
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

# The numbers of one run log (the game's lines; texts as crates\victory-gpu writes them).
function Read-RunLog([string]$Path) {
    $r = @{ Header = ''; First = $null; Last = $null; World = $null; Fps = (New-Object Collections.Generic.List[double]); Shown = (New-Object Collections.Generic.List[double]); FgOn = $false; Over50 = 0
        Longest = 0.0; Budget = 0; Oom = 0; Dropped = (New-Object Collections.Generic.List[double]); DroppedIndirect = (New-Object Collections.Generic.List[double]); Errors = 0; FirstErrors = @(); Stall = 0; NoProgress = 0
        Adapter = ''; Driver = ''; ExeArg = ''; Lines = 0; Stage = 0; HostCard = ''; Model = ''; Rejected = $false; Closed = $false
        Making = (New-Object Collections.Generic.List[object]); PipelineDiag = @(); PipelineWarnings = [ordered]@{}; Library = ''
        Layer = $null; Tail = (New-Object 'Collections.Generic.Queue[string]'); Reasons = @(); ExitCode = $null }
    $stampRe = [regex]'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z\s+([A-Z]+)\s+(\S+?):\s(.*)$'
    $ansi = [regex]'\x1b\[[0-9;]*m'
    # host.rs, the 5-second line: "<fps> fps, ..., <draws> draws/frame, dropped <n> without a host pipeline (<m> being
    # made) and <k> indirect" (the drops are per frame).
    $fpsRe = [regex]' fps, .*?, (\d+) draws/frame, dropped ([\d.]+) without a host pipeline \((\d+) being made\) and ([\d.]+) indirect'
    # frame_times.rs, every second.
    $ftRe = [regex]'frame times: (\d+) frames, median [\d.]+ ms, p95 [\d.]+, p99 [\d.]+, longest ([\d.]+)(?:; (\d+) over 50 ms)?'
    # streamline.rs: frames shown by frame generation (its own and the rendered ones it presents).
    $fgRe = [regex]'DLSS Frame Generation: (\d+) presents with it on, (\d+) off, (\d+) frames shown by it'
    $inBlock = $false; $lastFt = $null; $lastFg = $null; $past = $false
    $budgetSeconds = New-Object 'System.Collections.Generic.HashSet[string]'
    $keptSeconds = New-Object 'System.Collections.Generic.HashSet[string]'
    $errorKinds = [ordered]@{}
    $parse = { param($s) [datetime]::Parse($s, $inv, [Globalization.DateTimeStyles]'AdjustToUniversal,AssumeUniversal') }
    # (Shared for writing: the log of a run still going, or of a launcher window still open, can be read.)
    $reader = New-Object IO.StreamReader((New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]'ReadWrite, Delete')), [Text.Encoding]::UTF8)
    try {
    while ($null -ne ($raw = $reader.ReadLine())) {
        $r.Lines++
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
        if ($r.Lines -le 3 -and $l.StartsWith('# console=')) { $r.Header = $l; continue }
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
            elseif ($r.Stage -lt 5 -and $target -eq 'victory_gpu::pipeline::host' -and $msg.StartsWith('host pipeline shaders=')) { $r.Stage = 5 }
            elseif ($r.Stage -lt 6 -and $target -eq 'victory_gpu::queue' -and $msg.StartsWith('frame presented ')) { $r.Stage = 6 }
            elseif ($target -eq 'victory_hle::modules::lifecycle' -and $msg.StartsWith('window closed: suspending the title')) { $r.Closed = $true }
        }
        if ($details) {
            if ($target -eq 'victory_gpu::pipeline::library' -and $msg -match '^(?:no host pipeline library|host pipeline library (?:loaded|rejected))') {
                $r.Library = $msg
            } elseif ($level -eq 'WARN' -and $target -like 'victory_gpu::*' -and $msg -match '^(no host pipeline:|host (?:mesh )?pipeline refused|a pipeline creation method that is not implemented|shader does not translate)') {
                $r.PipelineWarnings[$Matches[1]] = $msg
            } elseif ($target -eq 'victory_gpu::host' -and $msg -match '^dropped [\d.]+/frame without a host pipeline:') {
                $r.PipelineDiag = @(($r.PipelineDiag + $msg) | Select-Object -Last 3)
            }
        }
        if ($level -eq 'ERROR') {
            # Distinct texts (numbers aside) with how often each came; cut to length only after Protect-Text.
            $r.Errors++
            $s = "$target`: $msg"; if ($s.Length -gt 400) { $s = $s.Substring(0, 400) }
            $key = $s -replace '\d+', '#'
            if ($errorKinds.Contains($key)) { $errorKinds[$key].N++ }
            elseif ($errorKinds.Count -lt 3) { $errorKinds[$key] = @{ Text = $s; N = 1 } }
        }
        if ($target -eq 'victory_gpu::frame_times') {
            $f = $ftRe.Match($msg)
            if ($f.Success) {
                if ($details -and [int]$f.Groups[1].Value -gt 0) { $r.Stage = 6 }
                $dt = if ($lastFt) { ($at - $lastFt).TotalSeconds } else { 1.0 }
                $lastFt = $at
                if ($r.World) {
                    $r.Fps.Add([double]$f.Groups[1].Value / $(if ($dt -gt 0.5 -and $dt -lt 2) { $dt } else { 1.0 }))
                    $r.Over50 += [int]("0" + $f.Groups[3].Value)
                    $r.Longest = [math]::Max($r.Longest, [double]::Parse($f.Groups[2].Value, $inv))
                }
            }
            continue
        }
        if ($target -eq 'victory_gpu::host' -and $msg.IndexOf(' draws/frame, dropped ') -ge 0) {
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
        if ($target -eq 'victory_gpu::streamline') {
            $f = $fgRe.Match($msg)
            if ($f.Success) {
                $el = if ($lastFg) { ($at - $lastFg).TotalSeconds } else { 0 }
                $lastFg = $at
                if ([int]$f.Groups[1].Value -gt 0) { $r.FgOn = $true }
                if ($r.World -and $el -gt 0 -and [int]$f.Groups[1].Value -gt 0) { $r.Shown.Add([double]$f.Groups[3].Value / $el) }
                continue
            }
            if (-not $r.Adapter -and $msg -match 'Streamline loaded .*adapter="([^"]+)"') { $r.Adapter = $Matches[1] }
            if (-not $r.Driver -and $msg -match 'driver (\d+\.\d+)') { $r.Driver = $Matches[1] }
        }
    }
    }
    finally { $reader.Dispose() }
    $r.Budget = [math]::Max($budgetSeconds.Count, $keptSeconds.Count)
    $r.FirstErrors = @($errorKinds.Values | ForEach-Object { if ($_.N -gt 1) { "$($_.N)x $($_.Text)" } else { $_.Text } })
    if ($r.Header -match "-Exe '((?:[^']|'')+)'") { $r.ExeArg = $Matches[1] -replace "''", "'" }
    return $r
}

# The settings the run had, from the launcher's first line ("# console=... switches: K=V ...").
function Get-ModeText([string]$Header) {
    if (-not $Header) { return '' }
    $sw = @{}
    foreach ($m in [regex]::Matches($Header, '(VICTORY_[A-Z0-9_]+)=(\S*)')) { $sw[$m.Groups[1].Value] = $m.Groups[2].Value }
    $console = if ($Header -match 'console=(\S+)') { $Matches[1] } else { '' }
    $build = if ($Header -match 'build=(\S+)') { $Matches[1] } else { '' }
    $dlss = if ($sw.VICTORY_DLSS -eq '1') { "DLSS $($sw.VICTORY_DLSS_MODE)" } else { 'no DLSS' }
    $fg = if ($sw.VICTORY_FRAMEGEN -eq '1') { "frame generation $(if ($sw.VICTORY_FRAMEGEN_X) { $sw.VICTORY_FRAMEGEN_X } else { 2 })x" } else { 'no frame generation' }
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
    if ($Run.World -and -not $Run.Layer -and -not $Crash.Records.Count -and
        ($Run.ExitCode -eq '0' -or (-not $Run.ExitCode -and (-not $errorEnd -or $Run.Closed)))) { return }

    $layer = $Run.Layer
    if (-not $layer) { $layer = Find-LayerNote $From $To }
    $switches = [ordered]@{}
    foreach ($name in 'READ_BOUNCE','COMPILER_GUARD','AMD_SIZE_HANDLE','LIST_TWINS_MOVED','DLSS','FRAMEGEN') {
        $key = 'VICTORY_' + $name
        $switches[$key] = if ($Run.Header -match (" switches:.*?\s" + $key + '=(\S*)')) { $Matches[1] } else { 'unset' }
        if ($switches[$key] -match '[\\/]') { $switches[$key] = '<path>' }
    }
    'Switches: ' + (($switches.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' ')
    if ($layer) {
        "Layer:     $($layer.Summary)"
        if ($layer.Frames.Count) { 'Frames:    ' + ($layer.Frames -join ' < ') }
    }
    $stages = 'no startup step logged','launcher','device','shader model check','first shaders translated','first pipelines made','first frame'
    $stage = if ($Run.World) { 'world' } else { $stages[$Run.Stage] + ' (log ends before world)' }
    "Last step: $stage$(if ($null -ne $Run.ExitCode) { ", process exit $($Run.ExitCode)" })"
    $card = if ($Run.HostCard) { $Run.HostCard } else { 'not logged' }
    "Direct3D:  host card $card | highest shader model $(if ($Run.Model) { $Run.Model } else { 'not logged' })"
    $core = $null; $runtime = 'could not check'; $sdk = 'could not check'
    try {
        if ($Build -notin @('release','diag')) { $Build = 'release' }
        $bin = Join-Path $repo "target\$Build"
        $core = Test-Path -LiteralPath (Join-Path $bin 'D3D12\D3D12Core.dll') -PathType Leaf -ErrorAction Stop
        if ($core) {
            $version = (Get-Item -LiteralPath (Join-Path $bin 'D3D12\D3D12Core.dll')).VersionInfo
            $runtime = "present ($($version.FileMajorPart).$($version.FileMinorPart).$($version.FileBuildPart).$($version.FilePrivatePart))"
        } else { $runtime = 'missing' }
        $sl = if ($env:VICTORY_STREAMLINE_DIR) { $env:VICTORY_STREAMLINE_DIR } else { Join-Path $repo 'nvidia-sdk\Streamline\bin\x64' }
        $missing = @('sl.interposer.dll','sl.common.dll','sl.dlss.dll','sl.dlss_g.dll','sl.reflex.dll','sl.pcl.dll','nvngx_dlss.dll','nvngx_dlssg.dll' |
            Where-Object { -not (Test-Path -LiteralPath (Join-Path $sl $_) -PathType Leaf) })
        $sdk = "NVIDIA $(8 - $missing.Count)/8 files | AMD FSR 3 $(if (Test-FsrFiles (Get-FsrDir $repo)) { 'present' } else { 'missing or incomplete' })"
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
        elseif ($Run.Rejected -and $Windows -match 'Windows 10' -and $core -eq $false) { "Windows 10 without Microsoft's newer Direct3D 12 runtime: double-click Get-D3D12.cmd" }
        elseif ($Run.Rejected) { 'Direct3D 12 rejected the required shader model or root signature' }
        elseif ($Run.Closed) { 'closed by the user' }
        elseif ($terminal -match '(?im)^(?:\S+Z\s+ERROR\s|Error:|fatal error:).*0x8007000E' -or $Run.ExitCode -eq '-2147024882') { 'ran out of memory (0x8007000E)' }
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
    & $say "VIctory run report, made $((Get-Date).ToString('yyyy-MM-dd HH:mm', $inv)) (no names or paths in it)"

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
        $name = if ($run -and $run.Adapter) { $run.Adapter } else { '' }
        $vc = @(Get-CimInstance Win32_VideoController -OperationTimeoutSec 3 -ErrorAction SilentlyContinue)
        $card = if ($name) { $vc | Where-Object { $_.Name -eq $name } | Select-Object -First 1 } else { $vc | Where-Object { $_.Name -match 'NVIDIA|AMD|Radeon|Arc' } | Select-Object -First 1 }
        if (-not $name -and $card) { $name = $card.Name }
        $mb = if ($checks) { Get-CardOwnMB $env:VICTORY_ADAPTER } else { 0 }
        $drv = @()
        if ($run -and $run.Driver) { $drv += "driver $($run.Driver)" }
        if ($card -and $card.DriverVersion) { $drv += "($($card.DriverVersion))" }
        if ($name) { & $say "Card:      $name$(if ($mb -gt 0) { ", $mb MB of its own memory" })$(if ($drv) { ', ' + ($drv -join ' ') })" }
    }
    catch { }
    try {
        $ver = Get-ForkVersion
        $build = if ($run -and $run.Header -match 'build=(\S+)') { $Matches[1] } else { 'release' }
        $exe = Join-Path $repo "target\$build\victory.exe"
        $hash = if (Test-Path -LiteralPath $exe) { (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.Substring(0, 8) } else { '' }
        if ($ver -or $hash) { & $say "Fork:      $(if ($ver) { $ver } else { 'version not known' })$(if ($hash) { ", victory.exe SHA-256 $hash" })" }
    }
    catch { }

    # The run.
    if (-not $LogPath) { & $say 'Run log:   none found (start the game once through PLAY_FRAMEGEN.cmd).'; return $out }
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
    try { $mode = Get-ModeText $run.Header; if ($mode) { & $say "Mode:      $mode" } } catch { }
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
                & $say "Frames:    median $($fps.ToString('0.0', $inv)) rendered a second, $shownText, over $($after.ToString('0.0', $inv)) min in the world"
                $per = if ($after -gt 0.1) { ($run.Over50 / $after).ToString('0.0', $inv) } else { "$($run.Over50)" }
                & $say "Slow:      $per frames over 50 ms a minute ($($run.Over50) in all); the longest $($run.Longest.ToString('0', $inv)) ms"
            }
        }
        catch { }
        try {
            $d = Get-Median $run.Dropped; $di = Get-Median $run.DroppedIndirect
            if ($null -ne $d) { & $say "Dropped:   draws a frame without a pipeline: median $($d.ToString('0.#', $inv)), the most $(([double]($run.Dropped | Measure-Object -Maximum).Maximum).ToString('0.#', $inv)); indirect: median $(([double]$di).ToString('0.#', $inv))" }
        }
        catch { }
    }
    else { & $say 'World:     not reached in this log (no 5-second line with 1000 draws or more)' }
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
    try { & $say "Memory:    the card's memory past its budget in $($run.Budget) s of the run; $($run.Oom) pipelines refused for want of memory (0x8007000E)" } catch { }
    try {
        & $say "Errors:    $($run.Errors) ERROR lines$(if ($run.Errors) { '; the first kinds:' })"
        foreach ($e in $run.FirstErrors) { & $say "           $e" }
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
    # The game's folder the run had, from the log's first line (-Exe '...').
    try {
        if ($path) {
            $rd = New-Object IO.StreamReader((New-Object IO.FileStream($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]'ReadWrite, Delete')), [Text.Encoding]::UTF8)
            try { $l = $rd.ReadLine() } finally { $rd.Dispose() }
            if ($l -match "-Exe '((?:[^']|'')+)'") { $games += [IO.Path]::GetDirectoryName(($Matches[1] -replace "''", "'")) }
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
        $need = @('0 / 7 / 3', 'indirect: median 9', 'Library:   host pipeline library loaded', 'Pipeline warning: no host pipeline: test', 'Pipeline detail: dropped 8.1/frame', '4 ERROR lines', 'Stall:     card stall evidence', '1 pipelines refused', 'past its budget in 1 s', 'Frames:', 'E:\<game folder>', 'D:\<path>')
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
