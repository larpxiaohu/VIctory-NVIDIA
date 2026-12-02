# Before victory.exe starts: does this processor have AVX2? The exe is built for processors from 2013 on
# (x86-64-v3), so on an older one it would stop at its first instruction, before its own check (run.rs) could say why.
# Exit 3: no AVX2 (the message is printed; the launcher does not start the exe). Exit 0: AVX2 there, the check
# could not tell (an unknown never blocks), or VICTORY_SKIP_CPU_CHECK=1 (as in run.rs: a CPU emulator, for example).
# Works in PowerShell 7 and in Windows PowerShell 5.1.
if ($env:VICTORY_SKIP_CPU_CHECK -eq '1') { exit 0 }
# Only a shell running natively on an x64 processor is asked (on an ARM PC the exe runs under emulation: unknown).
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { exit 0 }
$has = $null
try {
    # PowerShell 7 (.NET Core 3.0 and later) answers at once. Its "no" is asked again of Windows below: .NET also
    # says no when its own vector use is turned off (DOTNET_EnableAVX2=0), which says nothing of the processor.
    $type = [Type]::GetType('System.Runtime.Intrinsics.X86.Avx2')
    if ($type -and $type.GetProperty('IsSupported').GetValue($null)) { $has = $true }
    else {
        # Windows PowerShell 5.1 (and PowerShell 7's "no"): PF_AVX2_INSTRUCTIONS_AVAILABLE = 40. An older Windows that
        # does not know feature 40 answers "no" for it, so a "no" counts only when the same Windows knows the features
        # of its group (PF_SSSE3_INSTRUCTIONS_AVAILABLE = 36, on every x64 processor since 2006 save the oldest AMD ones).
        if (-not ('VictoryCpu.Features' -as [type])) {
            Add-Type -Namespace VictoryCpu -Name Features -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint feature);'
        }
        if ([VictoryCpu.Features]::IsProcessorFeaturePresent(40)) { $has = $true }
        elseif ([VictoryCpu.Features]::IsProcessorFeaturePresent(36)) { $has = $false }
    }
}
catch { $has = $null }
if ($has -eq $false) {
    Write-Host 'This build needs a processor with AVX2 (most from 2013 or later; some budget models lack it). This PC''s processor does not have it, so the game cannot start.'
    exit 3
}
exit 0
