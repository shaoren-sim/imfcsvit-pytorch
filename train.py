import os
import argparse
import datetime
import operator  # Used for model selection metric monitoring

import torch
import random
from torch import nn
import numpy as np
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import v2 as T

from imfcs_pytorch.config.initialization import get_default_cfg, validate_cfg
from imfcs_pytorch.utils.tracking import (
    dump_yacs_as_yaml,
    save_model_checkpoint,
    CSVLogger,
)
from imfcs_pytorch.builders.optimizers import build_optimizer
from imfcs_pytorch.builders.schedulers import build_lr_scheduler

# Model import
from imfcs_pytorch.builders.model import build_model
from imfcs_pytorch.builders.transforms import (
    build_train_transforms,
    build_target_transforms,
)
from imfcs_pytorch.data.transforms.preprocessing.tensors import ToTorchTensor
from imfcs_pytorch.builders.dataset import build_dataset_from_simulator, build_simulator
# from imfcs_pytorch.data.dataset.queue import create_queue_dataset

# Validation set-specific logic.
from imfcs_pytorch.data.loader.validation import StoredValidationSetDataset
from imfcs_pytorch.evaluation.eval import evaluate
from imfcs_pytorch.evaluation.metrics import metric_greater_is_better

# Typing-only imports, only used for typehints
from yacs.config import CfgNode
from typing import List


def get_parser() -> argparse.ArgumentParser:
    """Creates the parser to initialize an experiment.

    This should follow the YACS convention of 'There is only one way to configure the same thing.' Preferably, no additional CLI arguments should be added here. Instead, add them to the YACS configuration file, such that they can be overriden using the --config-overrides option.

    Returns:
        argparse.ArgumentParser: CLI Argument Parser.
    """
    parser = argparse.ArgumentParser(description="Model training script.")
    parser.add_argument(
        "--cfg",
        required=True,
        metavar="FILE",
        help="Path to YACS config file in .yaml format.",
    )
    parser.add_argument(
        "--overrides",
        metavar="STRING",
        default=[],
        type=str,
        help=(
            "Modify experimental configuration from the command line. See https://github.com/rbgirshick/yacs#command-line-overrides for details. Inputs should be comma-separated: 'python train.py --config-overrides EXPERIMENT.NAME modified_exp MODEL.NAME timm_resnet_18'."
        ),
        nargs=argparse.ONE_OR_MORE,
    )
    parser.add_argument(
        "--ckpt",
        required=False,
        default=None,
        metavar="FILE",
        help="Path to an existing checkpoint, will trigger the resume function.",
    )

    return parser


def setup(config_path: str, cli_overrides: List[str]) -> CfgNode:
    """Initialize the experimental configuration, and return an immutable configuration as per the YACS convention.

    Args:
        config_path (str): Path to the YACS config file.
        cli_overrides (List[str]): CLI overrides for experimental parameters. Should be a list of

    Returns:
        CfgNode: _description_
    """
    cfg = get_default_cfg()

    # Merge overrides from the configuration file and command-line overrides.
    cfg.merge_from_file(config_path)
    cfg.merge_from_list(cli_overrides)

    # Validate the config file settings through assertions defined in classification/config/initialization.py
    validate_cfg(cfg)

    # If no seed is specified, generate a random seed as defined by the NumPy docs
    # This is here to ensure reproducibility, as the randomly generate seed will still be dumped into the workdir.
    if cfg.EXPERIMENT.SEED is None:
        # https://numpy.org/doc/stable/reference/random/index.html#random-quick-start
        import secrets

        cfg.EXPERIMENT.SEED = secrets.randbits(32)

    # Freeze the config file to make it immutable.
    cfg.freeze()

    return cfg


def main(cfg: CfgNode, resume_ckpt_path: str = None):
    """Conducts an experiment based on the input experimental config.

    Args:
        cfg (CfgNode): Experimental configuration in the YACS format.
    """
    # Perform seeding.
    torch.manual_seed(cfg.EXPERIMENT.SEED)
    np.random.seed(cfg.EXPERIMENT.SEED)
    random.seed(cfg.EXPERIMENT.SEED)

    # If active, turn on CUDNN benchmarking.
    if cfg.BACKEND.CUDNN_BENCHMARK:
        cudnn.benchmark = True

    # Extract the CUDA device that will be used.
    # TODO: Try to make this work with device="cpu", tentatively difficuly because the device also links to the CUDA compile function.
    device = cfg.EXPERIMENT.DEVICE
    task = cfg.EXPERIMENT.TASK
    do_ema = cfg.BAG_OF_TRICKS.EMA.DO_EMA

    # Build model
    model = build_model(cfg=cfg, output_list=cfg.TASK[task]["TARGETS"], device=device)
    # Add a reference to the model for eval purposes.
    model_to_eval = model

    if do_ema:
        model_ema = torch.optim.swa_utils.AveragedModel(
            model,
            multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(
                cfg.BAG_OF_TRICKS.EMA.EMA_DECAY
            ),
        )
        model_to_eval = model_ema
    else:
        model_ema = None

    # Create the transform chain
    train_transforms = build_train_transforms(
        cfg=cfg,
        device=device,
        disable_flag=cfg.TRANSFORMS.TRAIN.DISABLE,
    )

    if task == "REGRESSION":
        # Create target transforms if applicable.
        target_transforms = build_target_transforms(
            cfg=cfg,
            target_names=cfg.TASK.REGRESSION.TARGETS,
            transform_name_list=cfg.TASK.REGRESSION.TARGET_TRANSFORM,
        )
    # Build the datasets.
    # First, build the simulator
    simulator = build_simulator(cfg=cfg, device=device)
    simulator.start_simulation()  # Start the simulations.
    dataset_train = build_dataset_from_simulator(
        cfg=cfg,
        simulator=simulator,
        transforms=T.Compose([ToTorchTensor()]),
    )
    # If validation set is requested, extract specified number of elements from the training dataset.
    if cfg.VALIDATION.DO_VALIDATION:
        # Extract the monitored metric from the config file.
        monitored_metric = cfg.VALIDATION.MONITORED_METRIC

        # Create the storage dataset.
        dataset_eval = StoredValidationSetDataset()

        # Add elements to the validation dataset
        for i in range(cfg.VALIDATION.VALIDATION_SET_SIZE):
            _sample, _target = dataset_train.__getitem__(idx=i)
            _sample = _sample.unsqueeze(0).unsqueeze(0).to(device)
            _target = torch.Tensor(_target)

            # Apply augmentations and cast back
            with torch.no_grad():
                _sample = train_transforms(_sample)
            _sample = _sample.squeeze(0)

            if task == "REGRESSION":
                # Apply transformations for the targets if requested. (i.e. log, log10 etc.)
                for class_ind, target_transform in enumerate(target_transforms):
                    _target[class_ind] = target_transform(_target[class_ind])

            _target = _target.float().to(device, non_blocking=True)
            dataset_eval.add_sample_target_pair(_sample, _target)

        # "Prepare" the validation set, i.e. cast the stored sample/target pairs into Tensors for easy access.
        dataset_eval.prepare_dataset()

        dataloader_eval = DataLoader(
            dataset_eval,
            batch_size=cfg.DATALOADER.PER_STEP_BATCH_SIZE,
            num_workers=cfg.DATALOADER.NUM_WORKERS,
            pin_memory=cfg.BACKEND.DATALOADER_PIN_MEMORY,
        )
    else:
        monitored_metric = None
        dataloader_eval = None  # Default Dataloader to None for checks.

    # Building the dataloaders.
    dataloader_train = DataLoader(
        dataset_train,
        batch_size=cfg.DATALOADER.PER_STEP_BATCH_SIZE,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        pin_memory=cfg.BACKEND.DATALOADER_PIN_MEMORY,
    )

    # Build loss criterion
    if task == "REGRESSION":
        criterion = nn.MSELoss()

    # As per most modern publications, the learning rate is scaled based on the batch size.
    # absolute_lr = base_lr * total_batch_size / 256
    learning_rate = cfg.OPTIMIZER.BASE_LEARNING_RATE
    # if cfg.BACKEND.SCALE_LEARNING_RATE:
    #     print("Scaling learning rate based on batch size.")
    #     print(f"Apparent batch size = {total_batch_size}")
    #     learning_rate = learning_rate * total_batch_size / 256
    #     print(f"Scaled learning rate is {learning_rate}")

    # Build optimizer
    optimizer = build_optimizer(
        param_groups=model.parameters(),
        optimizer_type=cfg.OPTIMIZER.TYPE,
        learning_rate=learning_rate,
        weight_decay=cfg.OPTIMIZER.WEIGHT_DECAY,
        momentum=cfg.OPTIMIZER.MOMENTUM,
        betas=cfg.OPTIMIZER.BETAS,
        eps=cfg.OPTIMIZER.EPS,
    )

    # Build the learning rate scheduler
    lr_scheduler = build_lr_scheduler(
        optimizer=optimizer,
        lr_scheduler_type=cfg.LR_SCHEDULER.TYPE,
        total_steps=cfg.TRAINING.ITERATIONS,
        warmup_steps=cfg.LR_SCHEDULER.WARMUP_STEPS,
        min_lr=cfg.LR_SCHEDULER.MIN_LR,
        update_period=cfg.LR_SCHEDULER.UPDATE_PERIOD,
        milestones=cfg.LR_SCHEDULER.MILESTONES,
        lr_multiplicative_factor=cfg.LR_SCHEDULER.LR_MULTIPLICATIVE_FACTOR,
    )

    # Everything is good to go.
    # Before starting the training loop, initializing the workdir and logging tools.
    workdir_path = cfg.EXPERIMENT.WORKDIR
    checkpoints_folder = os.path.join(workdir_path, "checkpoints")
    logs_folder = os.path.join(workdir_path, "logs")
    os.makedirs(workdir_path, exist_ok=True)
    os.makedirs(checkpoints_folder, exist_ok=True)
    os.makedirs(logs_folder, exist_ok=True)

    # Assign the checkpoint save paths.
    save_best_model_path = os.path.join(checkpoints_folder, "best_model.ckpt")
    save_last_model_path = os.path.join(checkpoints_folder, "last.ckpt")
    save_final_model_path = os.path.join(checkpoints_folder, "final.ckpt")

    # Create the interval checkpointing folder if requested.
    if cfg.EXPERIMENT.CHECKPOINTING.DO_INTERVAL_CHECKPOINTING:
        os.makedirs(os.path.join(checkpoints_folder, "intervals"), exist_ok=True)

    # Initialize loggers.
    iter_csv_path = os.path.join(logs_folder, "iter_logs.csv")
    iter_csv_logger = CSVLogger(iter_csv_path)

    if cfg.LOGGING.DO_TENSORBOARD_LOGGING:
        tensorboard_writer = SummaryWriter(os.path.join(logs_folder, "tensorboard"))

    # Make a dump of the config file for reproducibility.
    dump_yacs_as_yaml(cfg, os.path.join(workdir_path, "config.yaml"))

    best_metric = 999999.9  # By default, use training loss, lower is better.
    comparison_op = operator.lt
    start_iter = 0  # By default, start from iter_index 0

    # If validation is requested, initialize the best metric based on whether greater = better.
    if monitored_metric is not None and metric_greater_is_better(
        metric_name=monitored_metric, task=cfg.EXPERIMENT.TASK
    ):
        best_metric = -999999.9
        comparison_op = operator.gt

    # Resume functionality if a --ckpt path is provided via the CLI.
    if resume_ckpt_path is not None:
        if not os.path.exists(resume_ckpt_path):
            print(
                f"Checkpoint {resume_ckpt_path} does not exist. Starting from scratch."
            )
        else:
            # Loading the checkpoint dict
            ckpt_dict = torch.load(resume_ckpt_path, map_location=device)

            # Loading the states of the model, optimizer and scheduler.
            model.load_state_dict(ckpt_dict["model_state_dict"], strict=True)
            optimizer.load_state_dict(ckpt_dict["optimizer_state_dict"])
            lr_scheduler.load_state_dict(ckpt_dict["lr_scheduler_state_dict"])

            # Load EMA model if requested.
            if do_ema:
                model_ema.load_state_dict(ckpt_dict["ema_state_dict"], strict=True)

            # Extracting the starting iteration and existing best metric. This will allow us to continue tracking the best existing model.
            start_iter = (
                ckpt_dict["iter"] + 1
            )  # Increment by 1, as the last iteration was already completed.
            best_metric = ckpt_dict["best_metric"]
            print(f"Resuming from checkpoint {resume_ckpt_path}.")
            print(
                f"Starting from iter {start_iter}, prior best metric: {best_metric:.4e}"
            )

            # Since our dataloader follows the `len()` property of the Dataset, we can modify it in-place.
            # Specifically, the training has to terminate on the right iteration count.
            # The full element count is defined from cfg.TRAINING.ITERATIONS * cfg.DATALOADER.PER_STEP_BATCH_SIZE
            # We can calculate the total number of elapsed elements, and subtract.
            dataset_train.total_sequences = (
                cfg.TRAINING.ITERATIONS - (ckpt_dict["iter"] + 1)
            ) * cfg.DATALOADER.PER_STEP_BATCH_SIZE

    # Training loop.
    model.train()
    for data_iter_step, (samples, targets) in enumerate(
        dataloader_train, start=start_iter
    ):
        samples = samples.unsqueeze(1).to(device, non_blocking=True)
        samples = train_transforms(samples)

        if task == "REGRESSION":
            # Apply transformations for the targets if requested. (i.e. log, log10 etc.)
            for class_ind, target_transform in enumerate(target_transforms):
                targets[:, class_ind] = target_transform(targets[:, class_ind])

        targets = targets.float().to(device, non_blocking=True)

        output = model(samples)
        loss = criterion(output, targets)

        # Optional flag that allows the code to break if NaN loss is achieved.
        if cfg.BACKEND.BREAK_WHEN_LOSS_NAN and torch.isnan(loss):
            # To properly terminate script execution, need to kill simulation thread.
            simulator.stop_simulation()
            raise RuntimeError(f"Loss became NaN at step {data_iter_step}.")

        # Backpropagate.
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping.
        if cfg.BAG_OF_TRICKS.GRADIENT_CLIPPING.DO_GRADIENT_CLIPPING:
            # See https://github.com/pytorch/pytorch/issues/309#issuecomment-327304962 for the proper implementation of gradient clipping.
            if cfg.BAG_OF_TRICKS.GRADIENT_CLIPPING.METHOD == "norm":
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=cfg.BAG_OF_TRICKS.GRADIENT_CLIPPING.NORM_MAX,
                    norm_type=cfg.BAG_OF_TRICKS.GRADIENT_CLIPPING.NORM_TYPE,
                    error_if_nonfinite=True,  # TODO: This value might need to change if AMP is used.
                )
            elif cfg.BAG_OF_TRICKS.GRADIENT_CLIPPING.METHOD == "value":
                torch.nn.utils.clip_grad_value_(
                    model.parameters(),
                    clip_value=cfg.BAG_OF_TRICKS.GRADIENT_CLIPPING.VALUE,
                )
        optimizer.step()

        # Update EMA model
        if do_ema:
            model_ema.update_parameters(model)

        training_loss = loss.detach().cpu().item()

        real_step_count = data_iter_step + 1

        # Log per-iteration
        print(
            f"{real_step_count}/{cfg.TRAINING.ITERATIONS}, train_loss: {training_loss:.4f}"
        )
        # Log per-interval. Includes evaluation logic.
        if real_step_count % cfg.LOGGING.LOGGING_ITER_INTERVAL == 0:
            iter_step_dict = {
                "step": data_iter_step,
                "learning_rate": lr_scheduler.get_last_lr()[0],
                "training_loss_iter": training_loss,
                "time": datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            }

            # If validation is requested
            # Do validation every interval.
            if cfg.VALIDATION.DO_VALIDATION:
                eval_metrics_dict = evaluate(
                    data_loader=dataloader_eval,
                    model=model_to_eval,
                    device=device,
                    task=cfg.EXPERIMENT.TASK,
                    target_names=cfg.TASK[cfg.EXPERIMENT.TASK].TARGETS,
                    use_amp=False,  # TODO: Either remove AMP or add to config.
                )
                iter_step_dict.update(eval_metrics_dict)

                # Check to see MONITORED_METRIC has improved.
                if comparison_op(eval_metrics_dict[monitored_metric], best_metric):
                    print(
                        f"{monitored_metric} improved from {best_metric:.4e} to {eval_metrics_dict[monitored_metric]:.4e}"
                    )
                    best_metric = eval_metrics_dict[monitored_metric]
                    print(f"Saving new best model to {save_best_model_path}")
                    save_model_checkpoint(
                        save_best_model_path,
                        data_iter_step,
                        model,
                        model_ema,
                        optimizer,
                        lr_scheduler,
                        best_metric,
                    )

            iter_csv_logger.write(iter_step_dict)
            if cfg.LOGGING.DO_TENSORBOARD_LOGGING:
                # Pop the "iter_step" key, since Tensorboard logs this as the 'global_step' parameter.
                iter_step_dict.pop("step")
                iter_step_dict.pop("time")

                for key, value in iter_step_dict.items():
                    tensorboard_writer.add_scalar(key, value, data_iter_step)

            # After every logging interval, save a checkpoint
            # This can be used to resume on unexpected terminations.
            save_model_checkpoint(
                save_last_model_path,
                data_iter_step,
                model,
                model_ema,
                optimizer,
                lr_scheduler,
                best_metric,
            )

        # This case is triggered when there is no evaluation set. In this case, the training loss is used for model selection.
        # This means you have more frequent checks for model performance without the validation set, as there is no interval.
        if not cfg.VALIDATION.DO_VALIDATION:
            if training_loss < best_metric:
                print(
                    f"Best training loss improved from {best_metric:.4e} to {training_loss:.4e}"
                )
                best_metric = training_loss
                print(f"Saving new best model to {save_best_model_path}")
                save_model_checkpoint(
                    save_best_model_path,
                    data_iter_step,
                    model,
                    model_ema,
                    optimizer,
                    lr_scheduler,
                    best_metric,
                )

        # Save in intervals if requested.
        if cfg.EXPERIMENT.CHECKPOINTING.DO_INTERVAL_CHECKPOINTING:
            if (
                data_iter_step
            ) % cfg.EXPERIMENT.CHECKPOINTING.CHECKPOINTING_INTERVAL == 0:
                save_model_checkpoint(
                    os.path.join(
                        checkpoints_folder,
                        "intervals",
                        f"interval_{data_iter_step}.ckpt",
                    ),
                    data_iter_step,
                    model,
                    model_ema,
                    optimizer,
                    lr_scheduler,
                    best_metric,
                )

        # After an iteration has passed, advance the lr_scheduler.
        lr_scheduler.step()

    # Perfom teardown of simulations on a separate thread.
    # Ensures no zombie threads after code concludes.
    simulator.stop_simulation()

    # Save a 'final' model after training fully concludes.
    save_model_checkpoint(
        save_final_model_path,
        data_iter_step,
        model,
        model_ema,
        optimizer,
        lr_scheduler,
        best_metric,
    )


if __name__ == "__main__":
    # Parse arguments from the CLI.
    args = get_parser().parse_args()
    config_file = args.cfg
    cli_overrides = args.overrides
    existing_ckpt = args.ckpt

    # Generates the experimental configuration node.
    cfg = setup(config_path=config_file, cli_overrides=cli_overrides)

    # Conduct the training loop.
    main(cfg, existing_ckpt)
