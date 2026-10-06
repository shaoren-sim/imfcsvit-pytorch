import torch
from torch.utils.data import Dataset

# Typing-specific imports
from typing import Tuple


class StoredValidationSetDataset(Dataset):
    def __init__(
        self,
    ):
        """Basic dataset class to allow for storage of a constant validation set.

        This implementation is required as the existing training-focused data-loading classes are based on queues, which do not retain samples after use. Since validation requires a constant data to provide meaningful model-selection metrics, this basic Dataset class allows sample/target pairs to be stored and reused.

        StoredValidationSetDataset classes should be constructed by adding in elements from a SimulationQueueDataset via the `add_sample_target_pair()` function.
        """

        # Store samples and targets as lists to start, once fully populated, cast to torch.Tensor.
        self.samples = []
        self.targets = []

        # Keep track of number of samples.
        self.total_samples = 0

        # Once dataset is fully populated, lock the dataset.
        # This will reflect the fact that `self.samples` and `self.targets` are converted to torch.Tehsors for more efficient data access.
        # Once the dataset is prepared, new samples cannot be added.
        self.dataset_prepared = False

    def add_sample_target_pair(self, sample: torch.Tensor, target: torch.Tensor):
        """Add a sample/target pair to the validation dataset.

        Args:
            sample (torch.Tensor): Network input sample.
            target (torch.Tensor): Network output target.
        """
        if self.dataset_prepared:
            raise RuntimeError(
                "Cannot add_sample_target_pair to dataset as `prepare_dataset()` was already called to cast the samples and targets into batched PyTorch Tensors."
            )

        self.samples.append(sample.detach().cpu())
        self.targets.append(target.detach().cpu())

        self.total_samples += 1

    def prepare_dataset(self):
        """Basic function that casts the internal samples/targets lists into batched PyTorch Tensors.

        This is optional, but recommended as array structures are more efficient for data storage and access than lists.
        """
        self.samples = torch.stack(self.samples, dim=0)
        self.targets = torch.stack(self.targets, dim=0)

        # Ensure that the sample and target arrays have the same batch dimension as the total count.
        if len(self.samples) != self.total_samples:
            raise ValueError(
                f"Batch dimension size of self.samples {len(self.samples)} not equal to self.total_samples {self.total_samples}."
            )
        if len(self.targets) != self.total_samples:
            raise ValueError(
                f"Batch dimension size of self.targets {len(self.targets)} not equal to self.total_samples {self.total_samples}."
            )

        self.dataset_prepared = True

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.samples[idx], self.targets[idx])
