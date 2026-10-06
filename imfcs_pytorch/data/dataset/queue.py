import torch
from torch.utils.data import Dataset
from imfcs_pytorch.data.simulation.utils.queue import SimulationQueue

# Typing-specific imports
from typing import Tuple
from torchvision.transforms import v2 as T


class SimulationQueueDataset(Dataset):
    def __init__(
        self,
        total_sequences: int,
        simulation_queue: SimulationQueue,
        transforms: T,
        **kwargs,
    ):
        """Wrapper around SimulationQueue objects to produce a PyTorch MapDataset.

        SimulationQueueDatasets should not be created manually. Instead, they should be instantiated within a SimulationInterface, which handles the parameter linking, thread spawning and teardown.

        Args:
            total_sequences (int): Total number of sequences to be simulated. Used for the __len__ property for ending the iteration process.
            simulation_queue (SimulationQueue): SimulationQueue object. Generally handled within the SimulationInterface.
            transforms (torch.nn.Module): PyTorch transformations. Generally composed using torchvision.transforms.v2.Compose.
        """
        self.total_sequences = total_sequences
        self.simulation_queue = simulation_queue
        self.transforms = transforms

        # Update to handle chunk-based data getting, rather than sample-by-sample.
        self.buffer_x = None
        self.buffer_y = None
        self.buffer_ptr = 0

    def __len__(self):
        return self.total_sequences

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.buffer_x is None or self.buffer_ptr >= len(self.buffer_x):
            while True:
                x_chunk, y_chunk = self.simulation_queue.get_result_from_queue()

                if x_chunk is not None:
                    self.buffer_x = x_chunk
                    self.buffer_y = y_chunk
                    self.buffer_ptr = 0
                    break
                else:
                    # Optional: wait if the queue is totally empty
                    print("Queue empty, waiting for retry.")

        # 2. Extract the next sample from the buffer
        x = self.buffer_x[self.buffer_ptr]
        y = self.buffer_y[self.buffer_ptr]

        # 3. Increment pointer for next __getitem__ call
        self.buffer_ptr += 1

        # 4. Convert and Transform
        inputs = torch.from_numpy(x)
        targets = torch.from_numpy(y)

        if self.transforms:
            inputs = self.transforms(inputs)

        return inputs, targets


def create_queue_dataset(
    total_sequences: int, simulation_queue: SimulationQueue, transforms: T = None
) -> Dataset:
    """Create a PyTorch MapDataset that interfaces with the simulation queue.

    Args:
        total_sequences (int): Maximum number of samples to allow. Used as a stop signal to break dataset iteration.
        simulation_queue (SimulationQueue): The simulation queue to use as a dataset source.
        transforms (torchvision.transforms.v2, optional): Transforms to apply to the image stacks during each __getitem__ call. Defaults to None.

    Returns:
        Dataset: MapDataset which extracts simulations from the simulation queue.
    """
    return SimulationQueueDataset(total_sequences, simulation_queue, transforms)
