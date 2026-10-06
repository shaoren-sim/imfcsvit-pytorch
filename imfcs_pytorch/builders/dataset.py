"""Collection of build methods for the different types of datasets.

To start, this will only include ports of the CUDA-based dimensionless simulations from the original paper. However, other methods such as file-based storage might be implemented."""

from numba import cuda as ncuda
from torch.utils.data import Dataset
from torchvision.transforms import v2

from imfcs_pytorch.data.dataset.additive import create_additive_dataset
from imfcs_pytorch.data.simulation.interface import (
    SimulationInterface,
)
from imfcs_pytorch.data.simulation.simulator.sim_2d import simulate as sim_2d_physical
from imfcs_pytorch.data.simulation.simulator.sim_3d import simulate as sim_3d_physical
from imfcs_pytorch.data.simulation.utils.numba_funcs import cuda_compile

from imfcs_pytorch.data.dataset.queue import create_queue_dataset

# Typing-specific imports
from yacs.config import CfgNode


def build_simulator(cfg: CfgNode, device: str) -> SimulationInterface:
    """Builder function for a simulator/queue class.

    This is necessary as simulators happen on a separate thread, and we start/teardown these threads using dedicated `start_simulation()` and `stop_simulation()` calls.

    If we obfuscate the simulator build step, we lose access to the `stop_simulation()` call, which means we will be stuck with zombie threads that cannot be terminated elegantly.

    For now, this is a workaround for that, though this might change when we start introducing datasets that work with disk-reads (such as pre-generated datasets).

    Args:
        cfg (CfgNode): YACS config object holding the transform setting parameters.
        device (str): Device to use for simulations.

    Returns:
        SimulationInterface: Simulator object.
    """
    # Setting the Numba CUDA context to a specific CUDA device ID.
    # This was added to ensure that simulation and PyTorch training occurs on the same device.
    cuda_device_ind = int("".join(filter(str.isdigit, device)))
    ncuda.select_device(cuda_device_ind)

    # Define the simulation function
    if cfg.SIMULATION.TYPE == "SIM_2D_PHYSICAL":
        simulate_scan_func = sim_2d_physical
    elif cfg.SIMULATION.TYPE == "SIM_3D_PHYSICAL":
        simulate_scan_func = sim_3d_physical
    else:
        raise ValueError(
            f"Invalid SIMULATION.TYPE {cfg.SIMULATION.TYPE} for build_simulator. Perhaps you forgot to add it to the `build_simulator` function (imfcs_pytorch/builders/dataset.py)?"
        )

    # We HARD DEPRECATE Wai Hoh's "modsig" config.
    if cfg.SIMULATION.PARAMETER_SAMPLING_STRATEGY == "modsig":
        raise ValueError(
            "SIMULATION.PARAMETER_SAMPLING_STRATEGY must be 'minmax'. Legacy 'modsig' is deprecated and removed."
        )
    simulator_interface = SimulationInterface

    # Determine the nature of the simulation, i.e. 2D or 3D.
    # This is necessary since we need to pre-define the particle positions array.
    # In the 2D case, this will have 2 position vectors, x and y
    # In the 3D case, this will have 3: x, y and z
    # In the physical cases, there are 2 additional dimensions to track the bleaching and triplet-blink spaces.
    # This will enforce a rule that any new added simulations need to have a marker indicating it's dimensionlity.
    # Currently, the decision is taken to require a DIMENSIONS key under the constants defined for each simulation.
    max_num_chunks = (
        cfg.SIMULATION.BACKEND.MAX_QUEUE_SIZE // cfg.SIMULATION.BACKEND.SIM_COUNT
    )
    max_num_chunks = max(max_num_chunks, 2)
    simulator = simulator_interface(
        simulation_type=cfg.SIMULATION.TYPE,
        total_simulations=cfg.TRAINING.ITERATIONS * cfg.DATALOADER.PER_STEP_BATCH_SIZE,
        stacks_per_simulation=cfg.SIMULATION.BACKEND.SIM_COUNT,
        target_model_params=cfg.TASK[cfg.EXPERIMENT.TASK]["TARGETS"],
        simulator_function=cuda_compile(
            max=cfg.SIMULATION.BACKEND.SIM_COUNT,
            seed=cfg.EXPERIMENT.SEED,
            # batch_size=cfg.DATALOADER.PER_STEP_BATCH_SIZE,
            device_id=cuda_device_ind,
        )(simulate_scan_func),
        sim_params_universal_constants=cfg.SIMULATION.CONSTANTS,
        sim_params_model_specific_constants=cfg.SIMULATION[cfg.SIMULATION.TYPE][
            "CONSTANTS"
        ],
        sim_params_model_specific_variables=cfg.SIMULATION[cfg.SIMULATION.TYPE][
            "VARIABLES"
        ],
        sim_dimensionality=cfg.SIMULATION[cfg.SIMULATION.TYPE]["DIMENSIONALITY"],
        max_queue_size=max_num_chunks,
        max_queue_retry_time=cfg.SIMULATION.BACKEND.QUEUE_RETRY_TIME,
    )

    return simulator


def build_dataset_from_simulator(
    cfg: CfgNode, simulator: SimulationInterface, transforms: v2.Compose
) -> Dataset:
    if cfg.SIMULATION.DATASET.TYPE == "standard":
        dataset = create_queue_dataset(
            total_sequences=simulator.total_sequences,
            simulation_queue=simulator.simulation_queue,
            transforms=transforms,
        )
    elif cfg.SIMULATION.DATASET.TYPE == "combination":
        dataset = create_additive_dataset(
            total_sequences=simulator.total_sequences,
            simulation_queue=simulator.simulation_queue,
            transforms=transforms,
        )
    return dataset
