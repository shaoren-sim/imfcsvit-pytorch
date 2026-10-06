"""This file contains functionality related to checking. These include:
- Greater than vs less than checks - Since metric improvements are not always in the same direction, we retain a list of metrics to ensure that improvements are properly tracked for model selection.
- Valid metrics for each task - Since metrics differ on a task-by-task basis, it is difficult to validate the specified MONITORED_METRIC in the YAML config files. The functionality here allows for invalid values to be caught before the code starts executing.
"""

# Metrics where lower = better
# These generally are loss functions.
LOWER_THAN_METRICS = {
    # There is no cross entropy support at the moment, so all classification metrics are higher=better.
    "CLASSIFICATION": [],
    "REGRESSION": ["val/mse"],
}

# Metrics where greater = better
GREATER_THAN_METRICS = {
    "CLASSIFICATION": [
        "val/accuracy",
        "val/recall",
        "val/precision",
        "val/f1_score",
        "val/macro_accuracy",
        "val/macro_recall",
        "val/macro_precision",
        "val/macro_f1_score",
        "val/macro_auc_roc",
    ],
    "REGRESSION": ["val/r2"],
}


def check_valid_metric(metric_name: str, task: str) -> bool:
    """Check to see if a `metric_name` is valid for the specified `task`.

    Args:
        metric_name (str): The metric name to validate.
        task (str): The task, generally defined under EXPERIMENT.TASK.

    Returns:
        bool: Whether the metric is valid (True) or otherwise (False).
    """
    # Extract the list of metrics based on the task.
    valid_metrics = LOWER_THAN_METRICS[task] + GREATER_THAN_METRICS[task]

    # In the case of regression, allow variations of the metric for individual targets.
    # For example, we could train a model to optimize for NO_OF_PARTICLES and CPS, but only do model selection on NO_OF_PARTICLES.
    # Can be considered to be "auxilliary losses".
    # This only applies if `metric_name` is in the format "val/METRIC_NAME/mse"
    # So, check if the metric name can be split into 3 parts, otherwise, not necessary.
    if task in ["REGRESSION"] and len(metric_name.split("/")) == 3:
        # Parse out the target in the provided name.
        # It will be the middle value from ['val', 'TARGET_NAME', 'metric_name']
        target_name = metric_name.split("/")[1]

        valid_metrics = (
            valid_metrics
            + [
                f"/{target_name}/".join(metric.split("/"))
                for metric in LOWER_THAN_METRICS[task]
            ]
            + [
                f"/{target_name}/".join(metric.split("/"))
                for metric in GREATER_THAN_METRICS[task]
            ]
        )

    return metric_name in valid_metrics


def metric_greater_is_better(
    metric_name: str,
    task: str,
) -> float:
    # In the case where the defined metric has 3 values, disregard the target name central value.
    if task in ["REGRESSION"] and len(metric_name.split("/")) == 3:
        # Split results in ['val', 'TARGET_NAME', 'metric_name']
        # Split out the TARGET_NAME variable.
        # Assume that all values are valid as validation has already happened in check_valid_metric.
        _parts = metric_name.split("/")
        metric_name = "/".join([_parts[0], _parts[-1]])

    # Return True if the metric is greater=better
    if metric_name in GREATER_THAN_METRICS[task]:
        return True
    else:  # Otherwise, for less=better, return False.
        return False
