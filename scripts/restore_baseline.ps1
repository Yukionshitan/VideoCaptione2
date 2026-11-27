[CmdletBinding()]
param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$workspacePath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$snapshotPath = [IO.Path]::GetFullPath((Join-Path $workspacePath '_backups\baseline-20261102'))
$manifestPath = Join-Path $workspacePath '_backups\baseline-20261102.manifest.json'
if (-not $snapshotPath.StartsWith($workspacePath + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Snapshot must remain inside this workspace'
}
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
foreach ($entry in $manifest.Files) {
    $sourcePath = [IO.Path]::GetFullPath((Join-Path $snapshotPath $entry.Path))
    if (-not $sourcePath.StartsWith($snapshotPath + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Invalid relative path in snapshot manifest'
    }
    if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) { throw "Missing snapshot file: $($entry.Path)" }
    if ((Get-Item -LiteralPath $sourcePath).Length -ne $entry.Length) { throw "Snapshot length mismatch: $($entry.Path)" }
}
foreach ($entry in $manifest.VerifiedHashes) {
    $actual = Get-FileHash -LiteralPath (Join-Path $snapshotPath $entry.Path) -Algorithm SHA256
    if ($actual.Hash -ne $entry.SHA256) { throw "Snapshot hash mismatch: $($entry.Path)" }
}
Write-Output "Snapshot verified: $($manifest.FileCount) files"
if (-not $Apply) {
    Write-Output 'Verification only. Close VideoCaptioner, then rerun with -Apply to restore.'
    return
}
if (Get-Process -Name VideoCaptioner,faster-whisper-xxl -ErrorAction SilentlyContinue) {
    throw 'Close VideoCaptioner and all transcription jobs before restoring'
}
$checkpointPath = [IO.Path]::GetFullPath((Join-Path $workspacePath ('_backups\before-restore-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))))
if (-not $checkpointPath.StartsWith($workspacePath + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid checkpoint path' }
New-Item -ItemType Directory -Path $checkpointPath | Out-Null
& robocopy.exe $workspacePath $checkpointPath /E /COPY:DAT /DCOPY:DAT /R:1 /W:1 /XJ /XD (Join-Path $workspacePath '_backups') (Join-Path $workspacePath '_staging') /NFL /NDL /NJH /NJS /NP
if ($LASTEXITCODE -ge 8) { throw 'Could not checkpoint current installation; baseline restore aborted' }
foreach ($relativePath in @('app\config.py', 'AppData\settings.json')) {
    $sourceHash = Get-FileHash -LiteralPath (Join-Path $workspacePath $relativePath) -Algorithm SHA256
    $checkpointHash = Get-FileHash -LiteralPath (Join-Path $checkpointPath $relativePath) -Algorithm SHA256
    if ($sourceHash.Hash -ne $checkpointHash.Hash) { throw "Checkpoint mismatch: $relativePath" }
}
# /E restores snapshot files and leaves additional models, reports and backups intact.
& robocopy.exe $snapshotPath $workspacePath /E /COPY:DAT /DCOPY:DAT /R:1 /W:1 /XJ /NFL /NDL /NJH /NJS /NP
if ($LASTEXITCODE -ge 8) { throw "Restore failed: robocopy exit $LASTEXITCODE" }
foreach ($entry in $manifest.VerifiedHashes) {
    $actual = Get-FileHash -LiteralPath (Join-Path $workspacePath $entry.Path) -Algorithm SHA256
    if ($actual.Hash -ne $entry.SHA256) { throw "Restore hash mismatch: $($entry.Path)" }
}
Write-Output "Baseline restored. Previous installation saved to $checkpointPath"
