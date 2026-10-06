import argparse
import math
import os

# typing-specific imports
from typing import List

import numpy as np
import onnx
import onnxruntime
import torch
import torch.backends.cudnn as cudnn
from torch import nn
from torchvision.transforms import v2 as T
from yacs.config import CfgNode

from imfcs_pytorch.builders.model import build_model
from imfcs_pytorch.builders.transforms import (
    _get_mean_stdev,
    _get_min_max,
    build_eval_transforms,
)
from inference import setup


def get_parser() -> argparse.ArgumentParser:
    """Creates the parser to initialize the ONNX exporting.

    This should follow the YACS convention of 'There is only one way to configure the same thing.' Preferably, no additional CLI arguments should be added here. Instead, add them to the YACS configuration file, such that they can be overriden using the --config-overrides option.

    Returns:
        argparse.ArgumentParser: CLI Argument Parser.
    """
    parser = argparse.ArgumentParser(description="PyTorch to ONNX export.")
    parser.add_argument(
        "--cfg",
        required=True,
        metavar="FILE",
        help="Path to YACS config file in .yaml format.",
    )
    parser.add_argument(
        "--out",
        required=False,
        default="exported_model.onnx",
        metavar="FILE",
        help="Path to YACS config file in .yaml format.",
    )
    parser.add_argument(
        "--overrides",
        metavar="STRING",
        default=[],
        type=str,
        help=(
            "Modify experimental configuration from the command line. See https://github.com/rbgirshick/yacs#command-line-overrides for details. Inputs should be comma-separated: `python inference.py --config-overrides EXPERIMENT.NAME modified_exp`."
        ),
        nargs=argparse.ONE_OR_MORE,
    )
    parser.add_argument(
        "--ckpt",
        required=False,
        default=None,
        metavar="FILE",
        help="Path to an existing checkpoint, if not provided, will load the best_model.ckpt file from the workdir defined in the provided config file.",
    )

    return parser


def build_reverse_target_transforms_pytorch(
    cfg: CfgNode, target_names: List[str], transform_name_list: List[str]
) -> List[callable]:
    """Modification of the existing reverse transforms method, where the numpy
    operations are replaced with PyTorch operations for proper ONNX casting."""
    # Construct the callable transforms list.
    callable_reverse_transforms = []

    for transform_name_string, target_name in zip(transform_name_list, target_names):
        if transform_name_string is None:
            callable_reverse_transforms.append(lambda x: x)

        elif transform_name_string == "log":
            callable_reverse_transforms.append(torch.exp)

        elif transform_name_string == "log10":
            callable_reverse_transforms.append(lambda x: 10**x)

        elif transform_name_string == "zscore":
            _mean, _stdev = _get_mean_stdev(cfg, target_name)
            # Use default arguments in lambda to capture current loop values
            callable_reverse_transforms.append(lambda x, m=_mean, s=_stdev: x * s + m)

        elif transform_name_string == "minmax":
            _min, _max = _get_min_max(cfg, target_name)
            _range = _max - _min
            callable_reverse_transforms.append(
                lambda x, r=_range, low=_min: x * r + low
            )

        elif transform_name_string == "log_minmax":
            _min, _max = _get_min_max(cfg, target_name)
            _log_min = math.log(_min)
            _log_max = math.log(_max)
            _log_range = _log_max - _log_min
            # Reverse: exp(x * log_range + log_min)
            callable_reverse_transforms.append(
                lambda x, r=_log_range, low=_log_min: torch.exp(x * r + low)
            )

        elif transform_name_string == "log_zscore":
            _min, _max = _get_min_max(cfg, target_name)
            _log_min = math.log(_min)
            _log_max = math.log(_max)
            _mean = (_log_max + _log_min) / 2.0
            _stdev = (_log_max - _log_min) / math.sqrt(12.0)
            # Reverse: exp(x * stdev + mean)
            callable_reverse_transforms.append(
                lambda x, s=_stdev, m=_mean: torch.exp(x * s + m)
            )

        else:
            raise ValueError(
                f"Unknown transform_name_string {transform_name_string}. "
                f"Must be [None, 'log', 'log10', 'zscore', 'minmax', 'log_minmax', 'log_zscore']"
            )

    return callable_reverse_transforms


class RegressionReverseTransform(nn.Module):
    def __init__(self, cfg: CfgNode):
        super().__init__()
        self.target_names = cfg.TASK[cfg.EXPERIMENT.TASK].TARGETS
        self.reverse_transforms = build_reverse_target_transforms_pytorch(
            cfg=cfg,
            target_names=self.target_names,
            transform_name_list=cfg.TASK[cfg.EXPERIMENT.TASK].TARGET_TRANSFORM,
        )

    def forward(self, x: torch.Tensor):
        transformed_columns = []
        for class_ind, reverse_target_transform in enumerate(self.reverse_transforms):
            transformed_columns.append(reverse_target_transform(x[:, class_ind]))
        return torch.stack(transformed_columns, dim=1)


class WrappedModel(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        input_transforms: T.Compose,
        output_transforms: nn.Module,
        target_list: List[str],
    ):
        super().__init__()
        self.model = model
        self.input_transforms = input_transforms
        self.output_transforms = output_transforms

    def forward(self, x):
        x = self.input_transforms(x)
        x = self.model(x)
        x = self.output_transforms(x)

        return torch.unbind(x, dim=1)


def main(
    cfg: CfgNode,
    output_fp: str,
    ckpt_path: str,
):
    # If active, turn on CUDNN benchmarking.
    if cfg.BACKEND.CUDNN_BENCHMARK:
        cudnn.benchmark = True

    task = cfg.EXPERIMENT.TASK
    target_list = cfg.TASK[cfg.EXPERIMENT.TASK]["TARGETS"]

    # Loading the checkpoint.
    if ckpt_path is None:
        # If no ckpt_path is provided, default to using the best.ckpt checkpoint.
        # This does assume that the workdir was not moved though.
        ckpt_path = os.path.join(
            cfg.EXPERIMENT.WORKDIR, "checkpoints", "best_model.ckpt"
        )
    ckpt_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    # Building the model.
    model = build_model(cfg=cfg, output_list=target_list, device="cpu")
    model.eval()

    # Load the checkpoint state dict.
    if not cfg.BAG_OF_TRICKS.EMA.DO_EMA:
        model.load_state_dict(ckpt_dict["model_state_dict"], strict=True)
    else:
        # If EMA, wrap model accordingly.
        model = torch.optim.swa_utils.AveragedModel(model)
        model.load_state_dict(ckpt_dict["ema_state_dict"], strict=True)

    # Build input transforms
    input_transforms = build_eval_transforms(
        cfg=cfg, device="cpu", for_onnx_transform=True
    )  # Skip the Tensor conversion and ToDevice() ops

    # Build output transforms
    if task == "REGRESSION":
        output_transforms = RegressionReverseTransform(cfg)

    wrapped_model = WrappedModel(
        model=model,
        input_transforms=input_transforms,
        output_transforms=output_transforms,
        target_list=target_list,
    )

    wrapped_model.eval()

    with torch.no_grad():
        dummy_input = torch.randn(
            1,
            1,
            cfg.SIMULATION.CONSTANTS.FRAMES,
            cfg.SIMULATION.CONSTANTS.NUM_PIXELS,
            cfg.SIMULATION.CONSTANTS.NUM_PIXELS,
        )
        print(wrapped_model)
        print(wrapped_model(dummy_input))

    torch.onnx.export(
        wrapped_model,
        (dummy_input,),
        output_fp,
        verbose=True,
        input_names=["input"],
        output_names=target_list,
        dynamic_axes={
            "input": {0: "batch_size"},
            **{name: {0: "batch_size"} for name in target_list},
        },  # Dynamic batch size for input and all outputs
    )

    onnx_model = onnx.load(output_fp)

    # Inject the full raw YAML string into metadata
    meta_yaml = onnx_model.metadata_props.add()
    meta_yaml.key = "CONFIG_YAML"
    meta_yaml.value = cfg.dump()  # Dumps the entire config as text

    onnx.save(onnx_model, output_fp)

    # Testing the ONNX model
    # Load the ONNX model (choose the appropriate filename)
    ort_session = onnxruntime.InferenceSession(
        output_fp
    )  # Or "wrapped_model_torchscript.onnx"

    # Prepare input data (NumPy array)
    input_numpy = dummy_input.numpy()

    # Run inference
    ort_inputs = {"input": input_numpy}
    ort_outputs = ort_session.run(output_names=target_list, input_feed=ort_inputs)

    # Verify the number of outputs
    print(
        f"Number of ONNX outputs: {len(ort_outputs)}"
    )  # Should be equal to len(target_list)

    # Verify the shape of each output
    for i, output_name in enumerate(target_list):
        print(
            f"Shape of output '{output_name}': {ort_outputs[i].shape}"
        )  # Should be (2,) - batch size

    # Compare with PyTorch (optional but highly recommended)
    with torch.no_grad():  # No gradients needed for comparison
        pytorch_outputs = wrapped_model(
            dummy_input
        )  # This will now return a tuple of tensors

    for i, (output_name, pytorch_output) in enumerate(
        zip(target_list, pytorch_outputs)
    ):
        pytorch_output_numpy = pytorch_output.numpy()
        onnx_output_numpy = ort_outputs[i]
        print(
            f"Comparing output '{output_name}': {pytorch_output_numpy}, {onnx_output_numpy}"
        )
        if np.allclose(pytorch_output_numpy, onnx_output_numpy, rtol=1e-3, atol=1e-5):
            print("  Outputs are numerically close.")
        else:
            print("  Outputs are DIFFERENT!")
            print(
                "    Max abs difference:",
                np.max(np.abs(pytorch_output_numpy - onnx_output_numpy)),
            )


if __name__ == "__main__":
    # Parse arguments from the CLI.
    args = get_parser().parse_args()
    config_file = args.cfg
    cli_overrides = args.overrides
    ckpt = args.ckpt
    out = args.out

    # Generates the experimental configuration node.
    cfg = setup(config_path=config_file, cli_overrides=cli_overrides)

    # Conduct the inference loop
    main(
        cfg=cfg,
        output_fp=out,
        ckpt_path=ckpt,
    )
