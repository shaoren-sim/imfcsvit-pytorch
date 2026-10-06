# This is for Linux and MacOS, if you are on windows, see `view_all_artifacts.ps` instead.

# Handle Ctrl+C cleanly to abort the entire sequence
trap "echo -e '\n[!] Exiting sequential viewer...'; exit 0" SIGINT SIGTERM

# Default parameters (override by passing arguments: ./view_all_artifacts.sh <folder> <target>)
PARENT_DIR="${1:-./onnx_artifact_outputs}"
TARGET="${2:-D1}"

# Check if parent directory exists
if [ ! -d "$PARENT_DIR" ]; then
    echo "Error: Directory '$PARENT_DIR' does not exist."
    exit 1
fi

# Find all artifact subdirectories matching 'artifact_*'
shopt -s nullglob
ARTIFACT_DIRS=("$PARENT_DIR"/artifact_*)
shopt -u nullglob

TOTAL=${#ARTIFACT_DIRS[@]}

if [ "$TOTAL" -eq 0 ]; then
    echo "No artifact folders found matching '$PARENT_DIR/artifact_*'."
    exit 1
fi

echo "================================================================================"
echo " Found $TOTAL artifact(s) in: $PARENT_DIR"
echo " Active Target: $TARGET"
echo " Tip: Close Napari to advance to the next file, or press Ctrl+C to abort."
echo "================================================================================"
echo ""

COUNT=1
for dir in "${ARTIFACT_DIRS[@]}"; do
    echo "--------------------------------------------------------------------------------"
    echo " [$COUNT/$TOTAL] Opening: $(basename "$dir")"
    echo "--------------------------------------------------------------------------------"
    
    # Launch Napari viewer for current artifact
    uv run artifact-viewer --folder "$dir" --target "$TARGET"
    
    COUNT=$((COUNT + 1))
done

echo ""
echo "================================================================================"
echo " Finished reviewing all $TOTAL artifacts!"
echo "================================================================================"

