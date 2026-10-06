# Quickstart
1. **Install `uv`:** [astral.sh/uv](https://docs.astral.sh/uv/)
2. **Edit the provided scripts based on your operating system (OS).**
   * Linux / macOS: `run_inference.sh`
   * Windows (PowerShell): `run_inference.ps1`
3. **Run script.**
   * Linux / macOS: `bash ./run_inference.sh`
   * Windows (PowerShell): `.\run_inference.ps1`

# Instructions and Explanations
## Step 1: Install `uv`
[`uv`](https://docs.astral.sh/uv) is a modern way of packaging and distributing Python programs, and it is the recommended way to run this code.

Follow the installation instructions on [https://docs.astral.sh/uv/getting-started/installation/#installation-methods](https://docs.astral.sh/uv/getting-started/installation/#installation-methods) to setup `uv` on your system.

`uv` will handle the installation of dependencies, saving time on environment setup.

## Step 2: Edit Runner Script
As the inference code requires quite a number of flags to account for different conditions, we provide runner scripts for all operating systems.

- Linux / macOS: `run_inference.sh`
- Windows (PowerShell): `run_inference.ps1`

Open the corresponding script file in your text editor of choice. The main arguments can be changed at the top-of-file.

```bash
MODEL_PATH="onnx_model_exports/1x1_488.onnx"
INPUT_FILES="data/*.tif"
OUTPUT_DIR="./onnx_artifact_outputs"
OUTPUT_FORMAT="artifact"
BC_ORDER=4
BATCH_SIZE=128
TILE_SIZE=24
USE_GPU=false
```

- `MODEL_PATH`: Path to model ONNX file. See `onnx_model_exports` for all models.
- `INPUT_FILES`: TIFF file(s) to execute inference on. Can either point to a single TIFF file, or a folder of TIFF files by using the glob `*.tif` syntax.
- `OUTPUT_DIR`: Folder to save outputs.
- `OUTPUT_FORMAT`: Must be `tif` or `artifact`. `tif` simply saves the model outputs as individual parameter video TIFFs. `artifact` produces the folder structure required by the `napari` artifact viewer.
- `BC_ORDER`: Polynomial bleach correction order.
- `USE_GPU`: Whether to use GPU-acceleration for inference. Only supports Nvidia GPUs. Will pull in additional dependencies.
- `BATCH_SIZE` and `TILE_SIZE`: Parameters affecting RAM use during inference. Current values are conservative, but analysis can be made faster by increasing.

## Step 2B: Run Program Directly
Alternatively, if you are comfortable with CLI arguments, you can directly use the inference CLI script directly:

- Linux/MacOS
    ```bash
    uv run onnx-inference \
        --onnx "onnx_model_exports/1x1_488.onnx" \
        --files "data/*.tif" \
        --format "artifact" \
        --output-folder "./onnx_artifact_outputs" \
        --bc-order 4
    ```
- Windows
    ```powershell
    uv run onnx-inference --onnx "onnx_model_exports\1x1_488.onnx" --files "data\*.tif" --format "artifact" --output-folder ".\onnx_artifact_outputs" --bc-order 4
    ```

> **Note** If you want to run with the GPU, use `uv run --with onnxruntime-gpu onnx-inference` instead

## Step 3: Analyze Outputs
The outputs are in the form of standard TIFF files, and can be analyzed in your program of choice.

`artifact` mode produces outputs that can be analyzed using the program in `artifact-based-napari`. See instructions there for more details.
