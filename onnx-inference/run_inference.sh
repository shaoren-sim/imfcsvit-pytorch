# For Linux and MacOS
# ==============================================================================
# CONFIGURATION - Edit these values as needed
# ==============================================================================
MODEL_PATH="onnx_model_exports/1x1_488.onnx"
INPUT_FILES="data/*.tif"
OUTPUT_DIR="./onnx_artifact_outputs"
OUTPUT_FORMAT="artifact"   # Options: 'artifact' (for Napari viewer) or 'tif'
BC_ORDER=4                 # Bleach correction order (0 = disabled, 4 = typical)
BATCH_SIZE=128             # Batch size for ONNX inference
TILE_SIZE=24               # Spatial tile size (lower to 12 if low on RAM)
USE_GPU=false              # Set to true for Nvidia CUDA acceleration, false for CPU

# ==============================================================================
# EXECUTION
# ==============================================================================

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "[!] Error: ONNX model not found at $MODEL_PATH"
    exit 1
fi

echo "================================================================================"
echo " Starting ONNX Inference"
echo " Model:   $MODEL_PATH"
echo " Files:   $INPUT_FILES"
echo " Format:  $OUTPUT_FORMAT"
echo " GPU:     $USE_GPU"
echo "================================================================================"

# Build GPU extra flag if requested
GPU_FLAG=""
if [ "$USE_GPU" = true ]; then
    GPU_FLAG="--with onnxruntime-gpu"
fi

# Run standalone inference using uv
uv run $GPU_FLAG onnx-inference \
    --onnx "$MODEL_PATH" \
    --files "$INPUT_FILES" \
    --format "$OUTPUT_FORMAT" \
    --output-folder "$OUTPUT_DIR" \
    --bc-order "$BC_ORDER" \
    --bs "$BATCH_SIZE" \
    --max-tile-size "$TILE_SIZE"

echo ""
echo "================================================================================"
echo " Inference complete! Results saved to: $OUTPUT_DIR"
echo "================================================================================"
