# For Windows Powershell

#==============================================================================
# CONFIGURATION - Edit these values as needed
# ==============================================================================
$MODEL_PATH    = "onnx_model_exports\1x1_488.onnx"
$INPUT_FILES   = "data\*.tif"
$OUTPUT_DIR    = ".\onnx_artifact_outputs"
$OUTPUT_FORMAT = "artifact"   # Options: 'artifact' (for Napari viewer) or 'tif'
$BC_ORDER      = 4            # Bleach correction order (0 = disabled, 4 = typical)
$BATCH_SIZE    = 128          # Batch size for ONNX inference
$TILE_SIZE     = 24           # Spatial tile size (lower to 12 if low on RAM)
$USE_GPU       = $false       # Set to $true for Nvidia CUDA acceleration, $false for CPU

# ==============================================================================
# EXECUTION
# ==============================================================================

# Check if model exists
if (-not (Test-Path $MODEL_PATH)) {
    Write-Error "Error: ONNX model not found at $MODEL_PATH"
    exit 1
}

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host " Starting ONNX Inference" -ForegroundColor Green
Write-Host " Model:   $MODEL_PATH" -ForegroundColor Gray
Write-Host " Files:   $INPUT_FILES" -ForegroundColor Gray
Write-Host " Format:  $OUTPUT_FORMAT" -ForegroundColor Gray
Write-Host " GPU:     $USE_GPU" -ForegroundColor Gray
Write-Host "================================================================================" -ForegroundColor Cyan

# Prepare arguments array
$ArgsList = @(
    "onnx-inference",
    "--onnx", $MODEL_PATH,
    "--files", $INPUT_FILES,
    "--format", $OUTPUT_FORMAT,
    "--output-folder", $OUTPUT_DIR,
    "--bc-order", $BC_ORDER,
    "--bs", $BATCH_SIZE,
    "--max-tile-size", $TILE_SIZE
)

# Prepend GPU extra flag if requested
if ($USE_GPU) {
    $ArgsList = @("--with", "onnxruntime-gpu") + $ArgsList
}

# Run standalone inference using uv
uv run $ArgsList

Write-Host ""
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host " Inference complete! Results saved to: $OUTPUT_DIR" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Cyan
