import os
import torch
import numpy as np
import tifffile
import pandas as pd

from typing import List


def process_output_map(
    output_path: str,
    output_map: torch.Tensor,
    output_format: str,
    taget_params_list: List[str],
):
    """Saves the output map in a format conducive for further analysis.

    The model output maps as NumPy arrays are not that easy to process during data analysis. This function allows these arrays to be saved in formats that can be easily processed in Pandas/Excel (CSV) or ImageJ/Fiji (TIFF).

    Args:
        output_path (str): Path to save outputs of desired formats.
        output_map (torch.Tensor): Output map of shape (TEMPORAL_WINDOWS, REGRESSION_TARGETS, WIDTH, HEIGHT)
        output_format (str): Expected output format. Supports 'tif' and 'csv'
        taget_params_list (List[str]): Regression target list. Generally defined from the YACS config file as TASK.REGRESSION.TARGETS.

    Raises:
        ValueError: Invalid output format.
    """
    if output_format == "tif":
        output_map_as_tif(output_path, output_map, taget_params_list)
    elif output_format == "csv":
        output_map_as_csv(output_path, output_map, taget_params_list)
    elif output_format == "all":
        # In the case of "all", we need to reformat the output path.
        _output_path_base_no_ext = os.path.splitext(output_path)[0]
        output_map_as_tif(
            f"{_output_path_base_no_ext}.tif", output_map, taget_params_list
        )
        output_map_as_csv(
            f"{_output_path_base_no_ext}.csv", output_map, taget_params_list
        )
    else:
        raise ValueError(
            f"--output-format must be in ['csv', 'tif', 'all'], got {output_format}."
        )


def output_map_as_tif(
    output_path: str, output_map: torch.Tensor, taget_params_list: List[str]
):
    """Saves the output map as a TIFF file, designed for easier analysis in software like ImageJ and Fiji.

    Since TIFFs are most easily readable when they are 3-dimensional (CHANNELS/TIME, WIDTH, HEIGHT), we do splitting over multiple files when there are multiple regression targets.

    Args:
        output_path (str): Path to save the output tif file.
        output_map (torch.Tensor): Output map of shape (TEMPORAL_WINDOWS, REGRESSION_TARGETS, WIDTH, HEIGHT)
        taget_params_list (List[str]): Regression target list. Generally defined from the YACS config file as TASK.REGRESSION.TARGETS.
    """
    # Get the shape of the tensor
    shape = output_map.shape

    # This case covers the situation where we perform averaging across all chunks, i.e. (C, X, Y) - where C is the number of predicted values.
    if len(shape) == 3:
        tifffile.imwrite(output_path, output_map)
    # This covers the case where there is no temporal windowing (temporal_windowing_strategy == None)
    # In this case, there is an additional chunk index column
    # Since 4D tifs are not entirely supported, we perform spliting across the different predicted values to produce multiple files per output map.
    elif len(shape) == 4:
        for ind, target_param_name in enumerate(taget_params_list):
            _parts = os.path.split(output_path)
            tifffile.imwrite(
                os.path.join(
                    _parts[0], f"_{target_param_name}".join(os.path.splitext(_parts[1]))
                ),
                output_map[:, ind],
            )


def output_map_as_csv(
    output_path: str, output_map: torch.Tensor, taget_params_list: List[str]
):
    """Saves the output map as a CSV file, designed for easier analysis in software like Excel or libraries like Pandas/Polar.

    To ensure maximal information is retained for possible reconstruction of the output maps, the CSV outputs will retain the x- and y-axis coordinates.

    Args:
        output_path (str): Path to save the output CSV file.
        output_map (torch.Tensor): Output map of shape (TEMPORAL_WINDOWS, REGRESSION_TARGETS, WIDTH, HEIGHT)
        taget_params_list (List[str]): Regression target list. Generally defined from the YACS config file as TASK.REGRESSION.TARGETS.
    """
    # Convert the output map of tensors into a map consisting of
    # Get the shape of the tensor
    shape = output_map.shape

    # This case covers the situation where we perform averaging across all chunks, i.e. (C, X, Y) - where C is the number of predicted values.
    if len(shape) == 3:
        # Reshape the tensor to 2D where the first dimension is flattened
        reshaped_output = output_map.reshape(shape[0], -1)

        # Create a list to store column names
        pred_col_names = []
        for i in range(reshaped_output.shape[0]):
            pred_col_names.append(taget_params_list[i])

        # Infer x_coords and y_coords from the shape of the output tensor
        x_coords, y_coords = torch.meshgrid(
            torch.arange(shape[1]), torch.arange(shape[2]), indexing="xy"
        )
        x_coords = x_coords.flatten().numpy()
        y_coords = y_coords.flatten().numpy()

        # Extract predicted values from the reshaped tensor
        predicted_values = reshaped_output.T

        # Create a DataFrame
        df = pd.DataFrame(
            {
                "x_coord": x_coords,
                "y_coord": y_coords,
                **{
                    pred_col_names[i]: predicted_values[:, i]
                    for i in range(len(pred_col_names))
                },
            }
        )
    # This covers the case where there is no temporal windowing (temporal_windowing_strategy == None)
    # In this case, there is an additional chunk index column
    elif len(shape) == 4:
        # Reshape the tensor to 2D where the first dimension is flattened
        reshaped_output = output_map.reshape(shape[0], shape[1], -1)

        # Create a list to store column names
        pred_col_names = []
        for i in range(reshaped_output.shape[1]):
            pred_col_names.append(taget_params_list[i])

        # Infer x_coords and y_coords from the shape of the output tensor
        x_coords, y_coords, t_coords = torch.meshgrid(
            torch.arange(shape[-2]),
            torch.arange(shape[-1]),
            torch.arange(shape[0]),
            indexing="xy",
        )
        t_coords = t_coords.flatten().numpy()
        x_coords = x_coords.flatten().numpy()
        y_coords = y_coords.flatten().numpy()

        # Extract predicted values from the reshaped tensor
        predicted_values = reshaped_output.T

        # Construct the prediction column values.
        pred_col_dict = {}
        for ind, pred_col_name in enumerate(pred_col_names):
            col_vals = predicted_values[:, ind]
            pred_col_dict[pred_col_name] = col_vals.flatten()

        # Create a DataFrame
        df = pd.DataFrame(
            {
                "chunk_ind": t_coords,
                "x_coord": x_coords,
                "y_coord": y_coords,
                **{k: v for k, v in pred_col_dict.items()},
            }
        )

    # Write DataFrame to CSV
    df.to_csv(output_path, index=False)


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
        output_map (Union[np.ndarray, torch.Tensor]): Model predictions (N_windows, N_targets, out_h, out_w).
        target_params_list (List[str]): List of regression target names (e.g. ['D1']).
        temporal_window_size (int): Temporal frame count per window.
        temporal_stride (int): Temporal stride between windows.
    """
    if isinstance(output_map, torch.Tensor):
        output_map = output_map.detach().cpu().numpy()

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
