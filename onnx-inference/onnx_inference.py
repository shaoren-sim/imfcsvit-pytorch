import argparse
import datetime
import glob
import os
from typing import List

import numba
import numpy as np
import onnxruntime as ort
import tifffile
import yaml
from tqdm import tqdm


def parse_list_of_files(filepath_args: List[str]) -> List[str]:
    list_of_files = []
    for filepath in filepath_args:
        if "*" in filepath:
            list_of_files.extend(glob.glob(filepath))
        else:
            list_of_files.append(filepath)

    if len(list_of_files) == 0:
        raise ValueError("No valid files found matching the provided paths/globs.")
    return sorted(list_of_files)


@numba.njit
def calc_intensity_trace_vect(input_signal: np.ndarray, ave_stride: int) -> np.ndarray:
    frames, pixels = input_signal.shape
    no_of_points = frames // ave_stride
    int_trace = np.zeros(shape=(no_of_points, pixels))
    for p in range(no_of_points):
        _start = p * ave_stride
        _end = (p + 1) * ave_stride
        sum1 = np.sum(input_signal[_start:_end], axis=0)
        int_trace[p] += sum1 / ave_stride
    return int_trace


@numba.njit
def calc_time_points(frames: int, ave_stride: int, frame_time: float) -> np.ndarray:
    no_of_points = frames // ave_stride
    int_time = np.empty(no_of_points)
    for p in range(no_of_points):
        int_time[p] = frame_time * (p + 0.5) * ave_stride
    return int_time


@numba.njit
def correct_intensities(
    input_trace: np.ndarray, poly_coeffs: np.ndarray, frame_time: float
) -> np.ndarray:
    frames = input_trace.shape[0]
    corrected_intensities = np.zeros(input_trace.shape)
    for t in range(frames):
        cor_func = np.zeros(poly_coeffs.shape[1])
        for i in range(len(poly_coeffs)):
            cor_func += poly_coeffs[i] * np.power(frame_time * (t + 0.5), i)

        # Bleach correction algorithm matching the Java implementation
        sqrt_term = np.sqrt(cor_func / poly_coeffs[0])
        corrected_intensities[t] = input_trace[t] / sqrt_term + poly_coeffs[0] * (
            1 - sqrt_term
        )
    return corrected_intensities


class StandaloneBleachCorrection:
    def __init__(self, poly_order: int, frame_time: float, ave_stride: int = 50):
        self.poly_order = poly_order
        self.frame_time = frame_time
        self.ave_stride = ave_stride

    def correct_tile(self, tile: np.ndarray) -> np.ndarray:
        f, h, w = tile.shape
        reshaped = tile.reshape(f, h * w).astype(np.float64)
        time_points = calc_time_points(f, self.ave_stride, self.frame_time)

        # Fit polynomial coefficients for every pixel in the tile simultaneously
        coeffs = np.polynomial.polynomial.polyfit(
            time_points,
            calc_intensity_trace_vect(reshaped, self.ave_stride),
            deg=self.poly_order,
        )

        corrected = correct_intensities(reshaped, coeffs, self.frame_time)
        return corrected.reshape(f, h, w)


def export_artifact(
    output_folder: str,
    filename: str,
    image_stack: np.ndarray,
    output_map: np.ndarray,
    target_params_list: List[str],
    temporal_window_size: int,
    temporal_stride: int,
):
    """Exports raw intensity maps and prediction output maps in the artifact format

    The generated directory structure is:
        <output_folder>/artifact_<filename>/
        ├── raws/
        │   ├── global_avg.tif         # 2D (out_h, out_w) pre-trimmed global raw mean
        │   └── window_means.tif       # 3D (N_windows, out_h, out_w) pre-trimmed window means
        └── output_maps/
            └── <filename>_<target>.tif # 3D (N_windows, out_h, out_w) target prediction maps

    Args:
        output_folder (str): Root folder to place the artifact directory in.
        filename (str): Base filename of the input stack (e.g. "Cell8.tif").
        image_stack (np.ndarray): Raw 3D image stack (T, H, W).
        output_map (np.ndarray): Model predictions (N_windows, N_targets, out_h, out_w).
        target_params_list (List[str]): List of regression target names (e.g. ['D1']).
        temporal_window_size (int): Temporal frame count per window.
        temporal_stride (int): Temporal stride between windows.
    """
    # Determine artifact directory paths
    base_name = os.path.splitext(os.path.basename(filename))[0]
    artifact_dir = os.path.join(output_folder, f"artifact_{base_name}")
    raws_dir = os.path.join(artifact_dir, "raws")
    vit_dir = os.path.join(artifact_dir, "output_maps")

    os.makedirs(raws_dir, exist_ok=True)
    os.makedirs(vit_dir, exist_ok=True)

    # Output map dimensions: (N_windows, N_targets, out_h, out_w)
    n_windows = output_map.shape[0]
    out_h = output_map.shape[-2]
    out_w = output_map.shape[-1]

    # Compute spatial cropping offset to trim raw borders to (out_h, out_w)
    _, H_img, W_img = image_stack.shape
    offset_y = (H_img - out_h) // 2
    offset_x = (W_img - out_w) // 2

    # Save global average window.
    global_avg = np.mean(image_stack, axis=0)
    global_avg_trimmed = global_avg[
        offset_y : offset_y + out_h, offset_x : offset_x + out_w
    ]
    tifffile.imwrite(
        os.path.join(raws_dir, "global_avg.tif"),
        global_avg_trimmed.astype(np.float32),
    )

    # Save 3D per-time windows.
    window_means = np.zeros((n_windows, out_h, out_w), dtype=np.float32)
    for i in range(n_windows):
        t_start = i * temporal_stride
        t_end = t_start + temporal_window_size
        chunk = image_stack[t_start:t_end]
        chunk_mean = np.mean(chunk, axis=0)
        window_means[i] = chunk_mean[
            offset_y : offset_y + out_h, offset_x : offset_x + out_w
        ]

    tifffile.imwrite(
        os.path.join(raws_dir, "window_means.tif"),
        window_means,
    )

    # Save model output maps.
    for idx, target_name in enumerate(target_params_list):
        target_file = os.path.join(vit_dir, f"{base_name}_{target_name}.tif")
        tifffile.imwrite(
            target_file,
            output_map[:, idx].astype(np.float32),
        )

    print(f"Artifact successfully saved to: {artifact_dir}")


def get_args():
    parser = argparse.ArgumentParser(
        description="Standalone ONNX Inference (No PyTorch)"
    )
    parser.add_argument("--onnx", required=True, help="Path to exported .onnx model")
    parser.add_argument("--files", nargs="+", required=True, help="Input TIFF files")
    parser.add_argument(
        "--format",
        required=False,
        default="tif",
        help="Output format, can be ['tif' or 'artifact']. Artifact format can be used with Napari-based viewer. Defaults to 'tif'.",
    )
    parser.add_argument("--output-folder", default=None)
    parser.add_argument(
        "--bc-order",
        type=int,
        default=0,
        help="Polynomial order (e.g. 4). 0 to disable.",
    )
    parser.add_argument("--bs", type=int, default=64, help="Inference batch size")
    parser.add_argument(
        "--max-tile-size", type=int, default=24, help="Spatial tile size for RAM safety"
    )
    return parser.parse_args()


def main():
    args = get_args()

    output_format = args.format
    if output_format not in ["tif", "artifact"]:
        raise ValueError(
            f"`--format` must be 'tif' or 'artifact', got `--format {output_format}`"
        )

    # Initialize ONNX session
    # Uses CUDA if available, otherwise CPU
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(args.onnx, providers=providers)
    input_name = sess.get_inputs()[0].name

    meta = sess.get_modelmeta().custom_metadata_map

    # Parse full config directly from ONNX header
    cfg = yaml.safe_load(meta["CONFIG_YAML"])

    # Extract parameters using standard dictionary lookups
    K = cfg["SIMULATION"]["CONSTANTS"]["NUM_PIXELS"]
    win_size = cfg["SIMULATION"]["CONSTANTS"]["FRAMES"]
    task = cfg["EXPERIMENT"]["TASK"]
    TARGETS = cfg["TASK"][task]["TARGETS"]

    sim_type = cfg["SIMULATION"]["TYPE"]
    frame_time = cfg["SIMULATION"][sim_type]["CONSTANTS"]["FRAME_TIME"]
    stride = win_size  # For simplicity, only offer non-overlapping temporal windows.

    output_folder = (
        args.output_folder
        or f"./outputs_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(output_folder, exist_ok=True)

    # Setup Bleach Correction
    bc_module = None
    if args.bc_order > 0:
        bc_module = StandaloneBleachCorrection(args.bc_order, frame_time)

    file_paths = parse_list_of_files(args.files)

    for fp in file_paths:
        print(f"Processing: {os.path.basename(fp)}")

        image_stack = tifffile.memmap(fp, mode="r")
        T_frames, H_img, W_img = image_stack.shape
        n_windows = (T_frames - win_size) // stride + 1

        # Substract global minimum (Standard ImFCSNet preprocessing)
        g_min = np.amin(image_stack)

        # Map size (Overlap strategy: result is smaller than input by K-1)
        out_h, out_w = H_img - K + 1, W_img - K + 1
        output_maps = np.zeros(
            (n_windows, len(TARGETS), out_h, out_w), dtype=np.float32
        )  # Shape: (N_windows, N_targets, out_h, out_w)

        # Spatial Tile Loop
        y_steps = range(0, out_h, args.max_tile_size)
        x_steps = range(0, out_w, args.max_tile_size)
        total_tiles = len(y_steps) * len(x_steps)

        with tqdm(total=total_tiles, desc="Processing tiles", unit="tile") as pbar:
            for y in y_steps:
                y_end = min(y + args.max_tile_size, out_h)
                for x in x_steps:
                    x_end = min(x + args.max_tile_size, out_w)
                    # 1. Extract raw tile + context
                    in_y_start, in_y_end = y, y_end + K - 1
                    in_x_start, in_x_end = x, x_end + K - 1
                    tile = image_stack[
                        :, in_y_start:in_y_end, in_x_start:in_x_end
                    ].astype(np.float32)

                    # 2. Bleach Correction (NumPy based)
                    if bc_module:
                        tile = bc_module.correct_tile(tile)
                    tile -= g_min

                    # 3. Create Windows for batching
                    # Instead of building windows_arr first:
                    batch_windows = []
                    batch_locs = []

                    for w_idx in range(n_windows):
                        t_start = w_idx * stride
                        t_end = t_start + win_size
                        for ty in range(y, y_end):
                            for tx in range(x, x_end):
                                ly, lx = ty - y, tx - x
                                win = tile[t_start:t_end, ly : ly + K, lx : lx + K]
                                batch_windows.append(win[np.newaxis, ...])
                                batch_locs.append((w_idx, ty, tx))

                                # Run inference immediately when batch size is reached
                                if len(batch_windows) == args.bs:
                                    batch = np.array(batch_windows, dtype=np.float32)
                                    outputs = sess.run(None, {input_name: batch})
                                    for t_idx in range(len(TARGETS)):
                                        batch_out = outputs[t_idx].flatten()
                                        for i, val in enumerate(batch_out):
                                            gw, gy, gx = batch_locs[i]
                                            output_maps[gw, t_idx, gy, gx] = val
                                    batch_windows.clear()
                                    batch_locs.clear()

                    # Process remaining items left in batch_windows
                    if batch_windows:
                        batch = np.array(batch_windows, dtype=np.float32)
                        outputs = sess.run(None, {input_name: batch})
                        for t_idx in range(len(TARGETS)):
                            batch_out = outputs[t_idx].flatten()
                            for i, val in enumerate(batch_out):
                                gw, gy, gx = batch_locs[i]
                                output_maps[gw, t_idx, gy, gx] = val
                    pbar.update(1)

        if output_format == "tif":
            base_name = os.path.splitext(os.path.basename(fp))[0]
            for idx, target_name in enumerate(TARGETS):
                target_file = os.path.join(
                    output_folder, f"{base_name}_{target_name}.tif"
                )
                tifffile.imwrite(
                    target_file,
                    output_maps[:, idx].astype(np.float32),
                )
        elif output_format == "artifact":
            export_artifact(
                output_folder=output_folder,
                filename=os.path.basename(fp),
                image_stack=image_stack,
                output_map=output_maps,
                target_params_list=TARGETS,
                temporal_window_size=win_size,
                temporal_stride=stride,
            )
    print(f"Inference complete. Outputs saved to: {output_folder}")


if __name__ == "__main__":
    main()
