import torch
from torch import nn

from torcheval.metrics import (
    MulticlassAccuracy,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassF1Score,
    MulticlassAUROC,
    MeanSquaredError,
    R2Score,
)

# Typing imports
from torch.utils.data import DataLoader
from typing import List


class MetricTrackerClassification(object):
    """This is a basic wrapper around torcheval's classification metric classes. This will be used to track the different metrics, and return them as a Tensorboard-compatible dictionary."""

    def __init__(self, target_names: List[str], device: str, suffix: str = ""):
        self.suffix = suffix
        num_classes = len(target_names)

        # Macro/Weighted metrics.
        self.accuracy = MulticlassAccuracy(num_classes=num_classes, device=device)
        self.recall = MulticlassRecall(num_classes=num_classes, device=device)
        self.precision = MulticlassPrecision(num_classes=num_classes, device=device)
        self.f1_score = MulticlassF1Score(num_classes=num_classes, device=device)

        # Macro metrics
        self.macro_accuracy = MulticlassAccuracy(
            average="macro", num_classes=num_classes, device=device
        )
        self.macro_recall = MulticlassRecall(
            average="macro", num_classes=num_classes, device=device
        )
        self.macro_precision = MulticlassPrecision(
            average="macro", num_classes=num_classes, device=device
        )
        self.macro_f1_score = MulticlassF1Score(
            average="macro", num_classes=num_classes, device=device
        )
        self.macro_auc_roc = MulticlassAUROC(
            num_classes=num_classes, average="macro", device=device
        )

    def update(self, output: torch.Tensor, targets: torch.Tensor):
        # We do not need to cast the output per-class probabilities, as torcheval handles that internally

        # Macro/Weighted metrics.
        self.accuracy.update(output, targets)
        self.recall.update(output, targets)
        self.precision.update(output, targets)
        self.f1_score.update(output, targets)

        # Macro metrics
        self.macro_accuracy.update(output, targets)
        self.macro_recall.update(output, targets)
        self.macro_precision.update(output, targets)
        self.macro_f1_score.update(output, targets)
        self.macro_auc_roc.update(output, targets)

    def return_metrics(self) -> dict:
        return {
            f"val/accuracy{self.suffix}": self.accuracy.compute().item(),
            f"val/recall{self.suffix}": self.recall.compute().item(),
            f"val/precision{self.suffix}": self.precision.compute().item(),
            f"val/f1_score{self.suffix}": self.f1_score.compute().item(),
            f"val/macro_accuracy{self.suffix}": self.macro_accuracy.compute().item(),
            f"val/macro_recall{self.suffix}": self.macro_recall.compute().item(),
            f"val/macro_precision{self.suffix}": self.macro_precision.compute().item(),
            f"val/macro_f1_score{self.suffix}": self.macro_f1_score.compute().item(),
            f"val/macro_auc_roc{self.suffix}": self.macro_auc_roc.compute().item(),
        }


class MetricTrackerRegression(object):
    """This is a basic wrapper around torcheval's regression metric classes. This will be used to track the different metrics, and return them as a Tensorboard-compatible dictionary."""

    def __init__(self, target_names: List[str], device: str, suffix: str = ""):
        self.target_names = target_names
        self.suffix = suffix

        # Overall metrics (averaged over all classes)
        self.overall_mse = MeanSquaredError(device=device)
        self.overall_r2 = R2Score(device=device)

        # Per-target metrics
        self.per_target_mse = MeanSquaredError(multioutput="raw_values", device=device)
        self.per_target_r2 = R2Score(multioutput="raw_values", device=device)

    def update(self, output: torch.Tensor, targets: torch.Tensor):
        # We do not need to cast the output per-class probabilities, as torcheval handles that internally

        # Macro/Weighted metrics.
        self.overall_mse.update(output, targets)
        self.overall_r2.update(output, targets)
        self.per_target_mse.update(output, targets)
        self.per_target_r2.update(output, targets)

    def return_metrics(self) -> dict:
        return_dict = {
            f"val/mse{self.suffix}": self.overall_mse.compute().item(),
            f"val/r2{self.suffix}": self.overall_r2.compute().item(),
        }

        # Add each target-specific metric to the dict:
        per_target_mse = self.per_target_mse.compute()
        for _mse, target_name in zip(per_target_mse, self.target_names):
            return_dict[f"val/{target_name}/mse"] = _mse.item()

        per_target_r2 = self.per_target_r2.compute()
        for _r2, target_name in zip(per_target_r2, self.target_names):
            return_dict[f"val/{target_name}/r2"] = _r2.item()

        return return_dict


def evaluate(
    data_loader: DataLoader,
    model: nn.Module,
    device: str,
    task: str,
    target_names: List[str],
    use_amp: bool = False,
    suffix: str = "",
) -> dict:
    """Evaluation step that returns a dict of metrics.

    Args:
        data_loader (DataLoader): The evaluation dataloader.
        model (nn.Module): The model used for evaluation. Can be the EMA-enabled model if specified.
        device (str): Device to use for model forward passes.
        task (str): The identifer for the optimization task. Used to initialize the correct MetricTracker.
        target_names (List[str]): Name of targets. Used during regression to calculate per-target metrics.
        use_amp (bool, optional): Whether to use AMP for evaluation. Defaults to False.
        suffix (str, optional): Whether to append a suffix to the metric dictionary keys. Defaults to a blank string.

    Returns:
        dict: Dictionary of computed metrics. Included metrics depend on the specified task.
    """
    # switch to evaluation mode
    model.eval()

    # Initialize the torcheval metric trackers.
    if task.lower() == "regression":
        metric_tracker = MetricTrackerRegression(
            target_names, device=device, suffix=suffix
        )
    elif task.lower() == "classification":
        metric_tracker = MetricTrackerClassification(
            target_names, device=device, suffix=suffix
        )
    else:
        raise ValueError(f"Invalid task {task}.")

    with torch.no_grad():
        for samples, targets in data_loader:
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # compute output
            with torch.amp.autocast("cuda", enabled=use_amp):
                output = model(samples)

            metric_tracker.update(output, targets)

    # Once done with evaluation, cast the model back to .train() mode
    # Necessary as the original training loop assumes that the model is always in training mode.
    # A side effect of our training not being epoch-based, which means that we need to interject these changes.
    model.train()

    return metric_tracker.return_metrics()
