[CmdletBinding()]
param(
    [string] $Executable = (Join-Path $PSScriptRoot '../bin/plasfm_photos.exe'),
    [string] $OutputDirectory = (Join-Path $PSScriptRoot '../results'),
    [ValidateSet('auto', 'bare', 'masked', 'hct', 'all')]
    [string] $Mode = 'auto',
    [switch] $Compare,
    [switch] $Sensitivity,
    [string] $Python = 'python'
)
$ErrorActionPreference = 'Stop'
$cli = (Resolve-Path -LiteralPath $Executable).Path
$data = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../tests/data/six_photos')).Path
$images = @(Get-ChildItem -LiteralPath (Join-Path $data 'images') -File -Filter 'camera_0?.png' |
    Sort-Object Name | Select-Object -ExpandProperty FullName)
if ($images.Count -ne 6) { throw 'Expected six camera PNGs' }
$folder = [System.IO.Directory]::CreateDirectory($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)).FullName
if ($Sensitivity -and $Mode -notin @('all', 'auto', 'bare')) { throw 'Sensitivity uses the unmasked images' }
$runs = @($Mode)
if ($Mode -eq 'all') { $runs = @('auto', 'bare', 'masked', 'hct') }
if ($Sensitivity -and $Mode -eq 'auto') { $runs += 'bare' }
if ($Sensitivity) { $runs += @('focal600', 'focal800', 'focal960') }
foreach ($name in $runs) {
    $target = Join-Path $folder $name
    $extra = @()
    if ($name -eq 'masked') { $extra = @('--masks', (Join-Path $data 'masks'), '--adaptive') }
    if ($name -eq 'hct') { $extra = @('--matcher', 'hct') }
    if ($name -eq 'auto') {
        Write-Output 'Reconstructing from the six PNGs with automatic calibration'
    } else {
        $focal = 700
        if ($name -like 'focal*') { $focal = [int]$name.Substring(5) }
        $extra += @('--focal-px', $focal)
        Write-Output "Reconstructing $name with initial focal $focal px"
    }
    $log = Join-Path $folder "$name.log"
    & $cli --output $target @extra @images | Set-Content -LiteralPath $log -Encoding UTF8
    if ($LASTEXITCODE) {
        Get-Content -LiteralPath $log -Tail 10
        throw "Reconstruction failed for $name"
    }
    Get-Content -LiteralPath $log -Tail 2
}
# All reconstructions above finish before any evaluator can see the results.
if ($Compare) {
    foreach ($name in $runs) {
        $reference = 'bare'
        $flags = @()
        if ($name -in @('auto', 'masked')) { $reference = $name }
        if ($name -in @('auto', 'bare', 'masked')) { $flags = @('--check') }
        $target = Join-Path $folder $name
        & $Python -B (Join-Path $PSScriptRoot 'compare-photos.py') $target --mode $reference @flags
        if ($LASTEXITCODE) { throw "Comparison failed for $name" }
        if ($name -eq 'auto') {
            & $Python -B (Join-Path $PSScriptRoot 'compare-photos.py') $target --mode bare --output (Join-Path $target 'vs-bare')
            if ($LASTEXITCODE) { throw 'Comparison against the known-focal endpoint failed' }
        }
    }
    if ('auto' -in $runs -or 'bare' -in $runs) {
        & $Python -B (Join-Path $PSScriptRoot 'report-photos.py') $folder --output (Join-Path $folder 'index.html')
        if ($LASTEXITCODE) { throw 'Report generation failed' }
    }
}
