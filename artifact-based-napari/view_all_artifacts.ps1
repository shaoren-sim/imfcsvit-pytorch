param(
    [string]$ParentDir = ".\onnx_artifact_outputs",
    [string]$Target = "D1"
)

# 1. Verify parent directory exists
if (-not (Test-Path $ParentDir)) {
    Write-Error "Directory '$ParentDir' does not exist."
    exit 1
}

# 2. Find all matching artifact subfolders
$ArtifactDirs = Get-ChildItem -Path $ParentDir -Directory -Filter "artifact_*" | Sort-Object Name

if ($ArtifactDirs.Count -eq 0) {
    Write-Warning "No artifact folders found matching '$ParentDir\artifact_*'."
    exit 1
}

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host " Found $($ArtifactDirs.Count) artifact(s) in: $ParentDir" -ForegroundColor Green
Write-Host " Active Target: $Target" -ForegroundColor Green
Write-Host " Tip: Close Napari to advance to the next file, or press Ctrl+C to abort." -ForegroundColor Yellow
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host ""

$count = 1
foreach ($dir in $ArtifactDirs) {
    Write-Host "--------------------------------------------------------------------------------"
    Write-Host " [$count/$($ArtifactDirs.Count)] Opening: $($dir.Name)" -ForegroundColor Cyan
    Write-Host "--------------------------------------------------------------------------------"

    # Launch Napari viewer for current artifact
    uv run artifact-viewer --folder "$($dir.FullName)" --target "$Target"

    $count++
}

Write-Host ""
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host " Finished reviewing all $($ArtifactDirs.Count) artifacts!" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Cyan
