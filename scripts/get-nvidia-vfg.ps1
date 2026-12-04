# Fetches the official NVIDIA Video Effects (VFG) runtime DLLs (about 210 MB) from NVIDIA's
# official PyPI packages (`nvidia-vfx` 0.2.0.0 and, if needed, `nvidia-cuda-runtime-cu12`) into
# `nvidia-sdk\vfg` here (git-ignored), where `victory play` and `scripts\play-foxhound.ps1` look
# for them when `VICTORY_MENU_FG_TYPE=vfg` is selected.
# They are NVIDIA's files under NVIDIA's licences (saved beside them: read them); this repository
# does not and may not carry them, so each person gets them directly from NVIDIA's release.
# `Get-NVIDIA-VFG.cmd` in the repository folder (or `victory get-vfg`) runs this.
param(
    [string]$VfxVersion = '0.2.0.0',
    # Another folder than nvidia-sdk\vfg here (`victory get-vfg` names one under %LOCALAPPDATA%\victory\nvidia-sdk\vfg).
    [string]$To = ''
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
Add-Type -AssemblyName System.IO.Compression.FileSystem

$dest = if ($To) { $To } else { Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..')).Path 'nvidia-sdk\vfg' }
$dlls = 'cudart64_12.dll', 'NVCVImage.dll', 'nvngxruntime.dll', 'NVVideoEffects.dll', 'nvVFXVideoFrameGeneration.dll'

function Get-File([string]$Url, [string]$OutPath) {
    New-Item -ItemType Directory -Force (Split-Path $OutPath) | Out-Null
    $part = "$OutPath.part"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe --location --fail --silent --show-error --progress-bar --output $part $Url
        if ($LASTEXITCODE -ne 0) { Remove-Item $part -ErrorAction SilentlyContinue; throw "could not download $Url" }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $part -UseBasicParsing -ErrorAction Stop
    }
    Move-Item $part $OutPath -Force
}

function Get-PyPiWheel([string]$MetaUrl, [string]$PackageLabel) {
    $meta = Invoke-RestMethod -Uri $MetaUrl -Headers @{ 'User-Agent' = 'victory-get-nvidia-vfg' } -UseBasicParsing -ErrorAction Stop
    $wheel = @($meta.urls | Where-Object { $_.packagetype -eq 'bdist_wheel' -and $_.filename -match 'win_amd64\.whl$' }) | Select-Object -First 1
    if ($wheel) { return $wheel }
    # pypi.org holds only a small placeholder for some NVIDIA packages (nvidia-vfx): NVIDIA publishes the wheels on its
    # own package index, pypi.nvidia.com. Take the Windows x64 wheel of the same version there (abi3 first), with the
    # SHA-256 the index gives.
    $pkg = $meta.info.name; $ver = $meta.info.version
    $index = "https://pypi.nvidia.com/$pkg/"
    $page = Invoke-WebRequest -Uri $index -Headers @{ 'User-Agent' = 'victory-get-nvidia-vfg' } -UseBasicParsing -ErrorAction Stop
    $norm = $pkg -replace '-', '_'
    $links = [regex]::Matches($page.Content, 'href="([^"#]+)#sha256=([0-9a-fA-F]{64})"') | ForEach-Object {
        [pscustomobject]@{ filename = [IO.Path]::GetFileName($_.Groups[1].Value); href = $_.Groups[1].Value; sha = $_.Groups[2].Value } } |
        Where-Object { $_.filename -like "$norm-$ver-*-win_amd64.whl" }
    $pick = @($links | Where-Object { $_.filename -match '-abi3-' }) + @($links) | Select-Object -First 1
    if (-not $pick) { throw "No Windows x64 wheel found for $PackageLabel at $MetaUrl or $index" }
    $url = if ($pick.href -match '^https?://') { $pick.href } else { [Uri]::new([Uri]$index, $pick.href).AbsoluteUri }
    return [pscustomobject]@{ filename = $pick.filename; url = $url; digests = [pscustomobject]@{ sha256 = $pick.sha } }
}

function Expand-WheelFiles([string]$WheelPath, [string[]]$WantDlls, [string]$OutDir) {
    $licDir = Join-Path $OutDir 'licenses'
    New-Item -ItemType Directory -Force $OutDir, $licDir | Out-Null
    $zip = [System.IO.Compression.ZipFile]::OpenRead($WheelPath)
    try {
        foreach ($entry in $zip.Entries) {
            if (-not $entry.Name) { continue }
            $name = $entry.Name
            $isDll = $WantDlls | Where-Object { $_ -ieq $name } | Select-Object -First 1
            if ($isDll) {
                $out = Join-Path $OutDir $isDll
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $out, $true)
                Write-Host ("  {0}  {1:N1} MB" -f $isDll, ($entry.Length / 1MB))
                continue
            }
            if ($entry.FullName -match '(?i)(^|/)(licenses?/|[^/]*license[^/]*\.(txt|md|pdf)$|THIRD_PARTY[^/]*\.(txt|md)$|NOTICE(\.txt)?$)') {
                $out = Join-Path $licDir $name
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $out, $true)
            }
        }
    } finally {
        $zip.Dispose()
    }
}

Write-Host "NVIDIA Video Effects runtime (nvidia-vfx $VfxVersion) from NVIDIA's PyPI release (about 210 MB):"
$missing = @($dlls | Where-Object { -not (Test-Path -LiteralPath (Join-Path $dest $_)) })
if (-not $missing) {
    Write-Host "  all there already: $dest"
    exit 0
}

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("victory-vfg-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $tmp | Out-Null
try {
    $vfxWheel = Get-PyPiWheel "https://pypi.org/pypi/nvidia-vfx/$VfxVersion/json" "nvidia-vfx $VfxVersion"
    $vfxFile = Join-Path $tmp $vfxWheel.filename
    Write-Host "  Downloading $($vfxWheel.filename) ..."
    Get-File $vfxWheel.url $vfxFile
    if ($vfxWheel.digests.sha256) {
        $gotHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $vfxFile).Hash.ToLowerInvariant()
        if ($gotHash -ne $vfxWheel.digests.sha256.ToLowerInvariant()) {
            throw "SHA-256 mismatch for $($vfxWheel.filename): got $gotHash, expected $($vfxWheel.digests.sha256)"
        }
    }
    Expand-WheelFiles $vfxFile $dlls $dest

    if (-not (Test-Path -LiteralPath (Join-Path $dest 'cudart64_12.dll'))) {
        $cuWheel = Get-PyPiWheel 'https://pypi.org/pypi/nvidia-cuda-runtime-cu12/json' 'nvidia-cuda-runtime-cu12'
        $cuFile = Join-Path $tmp $cuWheel.filename
        Write-Host "  Downloading $($cuWheel.filename) for cudart64_12.dll ..."
        Get-File $cuWheel.url $cuFile
        if ($cuWheel.digests.sha256) {
            $gotHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $cuFile).Hash.ToLowerInvariant()
            if ($gotHash -ne $cuWheel.digests.sha256.ToLowerInvariant()) {
                throw "SHA-256 mismatch for $($cuWheel.filename): got $gotHash, expected $($cuWheel.digests.sha256)"
            }
        }
        Expand-WheelFiles $cuFile @('cudart64_12.dll') $dest
    }
} finally {
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

$stillMissing = @($dlls | Where-Object { -not (Test-Path -LiteralPath (Join-Path $dest $_)) })
if ($stillMissing) {
    throw "Incomplete NVIDIA VFG runtime in ${dest}; missing: $($stillMissing -join ', ')"
}
Write-Host "Ready in $dest (NVIDIA licences saved in $(Join-Path $dest 'licenses'))."
