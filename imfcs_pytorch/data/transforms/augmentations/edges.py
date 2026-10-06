"""This is an augmentation that aims to simulate real-life data, which is rarely isotropic.

The most basic implementation idea is to have an augmentation that 'kills' pixels by zero-ing them completely over the full frame time. This will simulate the edges in real-data by 'corrupting' the samples, which could give the model robustness to this.

This was motivated by the observation that our models tended to lose their structure-identifying capabilities when training for longer, which might mean that the model is starting to reach the memorization stage, and the fact that training data has no representation of non-homogeneous/non-isotropic data could become a problem.
"""

import torch


class KillPixels:
    def __init__(
        self,
        pixel_kill_chance: float,
        device: str,
    ):
        """Simple augmentation to randomly mask/zero-out pixels in an input sample.

        Args:
            pixel_kill_chance (float): Chance per-pixel to zero-out each value.
            device (str): Device of Tensor to speed up mask creation. Generally will be "cuda".
        """
        if not 0.0 <= pixel_kill_chance <= 1.0:
            raise ValueError(
                f"pixel_kill_chance must be a float in [0.0, 1.0]. Got {pixel_kill_chance}"
            )
        self.pixel_kill_chance = pixel_kill_chance
        self.device = device

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        """Corrupt input by zero-ing out pixels.

        Args:
            video (torch.Tensor): Input image stack.

        Returns:
            torch.Tensor: Corrupted input image stack with random pixels zero-ed out.
        """
        # The input image is in the shape [frame, pix_x, pix_y]
        # The goal here is to mask out pixels over all frames.
        # We do this via masking.
        mask = (
            torch.rand(video.shape[-2], video.shape[-1], device=self.device)
            > self.pixel_kill_chance
        )

        return video * mask


if __name__ == "__main__":
    video = torch.randint(1, 10, size=(5, 3, 3))

    pixel_kill_aug = KillPixels(0.1, "cpu")
    print(video)
    print(pixel_kill_aug(video))
