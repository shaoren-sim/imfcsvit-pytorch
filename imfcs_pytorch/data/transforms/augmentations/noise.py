"""A collection of noise-related data augmentations.

Generally applied during training to simulate the noisy photon detection process of EMCCD cameras.

Note that we deliberately try to speed up the noise generation process by relying on PyTorch. If you are experiencing slow noise generation, that might be due to the use of device="cpu", which does not benefit from the GPU-random number generation."""

import torch
import numpy as np

# Typing-specific imports
from typing import Tuple


class AddGaussianNoise:
    def __init__(
        self,
        gaussian_noise_scale_min: float,
        gaussian_noise_scale_max: float,
        device: Tuple[str, torch.device],
    ):
        """Data augmentation callable class to add Gaussian noise to an input.

        Args:
            gaussian_noise_scale_min (float): The minimum standard deviation to use for sampling from the Gaussian distribution.
            gaussian_noise_scale_max (float): The maximum standard deviation to use for sampling from the Gaussian distribution.
            device (Tuple[str, torch.device]): Device to use for noise generation.
        """
        self.gaussian_noise_scale_min = gaussian_noise_scale_min
        self.gaussian_noise_scale_max = gaussian_noise_scale_max

        self.device = device

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Add Gaussian noise to input.

        Args:
            image (torch.Tensor): Input image stack.

        Returns:
            torch.Tensor: Input image augmented with Gaussian noise.
        """
        # Add gaussian noise to image
        scale = torch.empty(1, device=self.device).uniform_(
            self.gaussian_noise_scale_min, self.gaussian_noise_scale_max
        )
        image += torch.randn(image.size(), device=self.device) * scale

        return image


class AddEMCCDNoise:
    def __init__(
        self,
        emccd_pdf: np.ndarray,
        emccd_min: int,
        emccd_noise_scale_min: float,
        emccd_noise_scale_max: float,
        scale_emccd_noise: bool = True,
        device: Tuple[str, torch.device] = "cpu",
    ):
        """Data augmentation callable class to add simulated EMCCD noise to an input.

        Args:
            emccd_pdf (np.ndarray): The probability density function extracted from a dark image.
            emccd_min (int): The minimum value required to shift the EMCCD PDF to have a mean of 0.
            emccd_noise_scale_min (float): The minimum scaling factor to apply to the EMCCD noise.
            emccd_noise_scale_max (float): Tme maximum scaling factor to apply to the EMCCD noise.
            scale_emccd_noise (bool, optional): Whether or not to apply EMCCD noise scaling. Original paper quotes "ased on our observation, using a “full" EMCCD noise, i.e. without multiplying a factor, results in a high training loss that is hard to decrease and the model may not perform well during validation. ". Defaults to True.
            device (Tuple[str, torch.device], optional): Device to use for noise generation. Defaults to "cpu".

        Raises:
            ValueError: Invalid input parameters.
        """
        # Verify values
        if not isinstance(emccd_pdf, np.ndarray):
            raise ValueError(
                f"emccd_pmf must be a NumPy ndarray. Got {type(emccd_pdf)}. Perhaps you forgot to call np.load() on the path?"
            )
        # Checking for valid ints is surprisingly tough
        # See https://stackoverflow.com/a/48940855
        if not int(emccd_min) == emccd_min:
            raise ValueError(
                f"emccd_min must be an int or similar. Got {type(emccd_min)}."
            )
        if scale_emccd_noise:
            if not isinstance(emccd_noise_scale_max, (int, float)):
                raise ValueError(
                    f"emccd_noise_scale_max must be a numeric int or float. Got {type(emccd_noise_scale_max)}."
                )
            if not isinstance(emccd_noise_scale_min, (int, float)):
                raise ValueError(
                    f"emccd_noise_scale_min must be a numeric int or float. Got {type(emccd_noise_scale_min)}."
                )

            if emccd_noise_scale_max <= emccd_noise_scale_min:
                raise ValueError(
                    f"For scaling EMCCD noise with scale_emccd_noise. emccd_noise_scale_max ({emccd_noise_scale_max}) must be greater than emccd_noise_scale_min ({emccd_noise_scale_min})."
                )

        # Derive cumulative density function (CDF) from the probability density function (PDF)
        self.emccd_cdf = torch.from_numpy(
            np.cumsum(emccd_pdf / np.sum(emccd_pdf))
        ).float()
        self.emccd_min = emccd_min

        # Parameters for noise scaling.
        self.scale_emccd_noise = scale_emccd_noise
        self.emccd_noise_scale_min = emccd_noise_scale_min
        self.emccd_noise_scale_max = emccd_noise_scale_max

        # Save device
        self.device = device

    def generate_emccd_noise(
        self, image_shape: torch.Size, device: Tuple[str, torch.device] = "cpu"
    ) -> torch.Tensor:
        if self.emccd_cdf.device != torch.device(device):
            self.emccd_cdf = self.emccd_cdf.to(device)

        # Sample uniform random values in image_shape
        u = torch.rand(image_shape, device=device)

        # LLM Optimization (Gemini 3.6 Flash) of insane prior code.
        # Use searchsorted (binary search) to find bin indices without memory expansion
        emccd_noise_counts = torch.searchsorted(self.emccd_cdf, u, side="right")
        emccd_noise_counts = torch.clamp(
            emccd_noise_counts, max=len(self.emccd_cdf) - 1
        )

        # Add offset.
        return emccd_noise_counts + self.emccd_min

        # Prior code for reference and checking.
        # Note the casting of the cdf to 2D form, which explodes VRAM use.
        # return (
        #     torch.argmax(
        #         (
        #             self.emccd_cdf.reshape(1, 1, 1, -1).to(device)
        #             > torch.rand(image_shape, device=device).unsqueeze(-1)
        #         ).float(),
        #         dim=-1,
        #     )
        #     + self.emccd_min
        # )

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        emccd_noise = self.generate_emccd_noise(image.shape, device=self.device).float()

        if self.scale_emccd_noise:
            # Vectorized noise scale generation.
            scale = torch.empty(
                (image.shape[0], 1, 1, 1, 1) if image.ndim == 5 else (1,),
                device=self.device,
            ).uniform_(self.emccd_noise_scale_min, self.emccd_noise_scale_max)

            emccd_noise *= scale

        return image + emccd_noise


class DarkImagePatternAugmentation:
    def __init__(self, mean_dark_image: np.ndarray, pixels_per_side: int, device: str):
        self.dark_image = torch.from_numpy(mean_dark_image).float()
        self.dim = self.dark_image.shape
        self.pixels_per_side = pixels_per_side
        self.device = device

        # PyTorch Generators for sampling.
        # Store device
        self.device = device

        # PyTorch Generators for sampling (Note: Uniform should ideally sample integers for indexing,
        # but since we cast the result to int later, this is fine, or we could use torch.randint later)
        # Using low=0, high=dim - pixels_per_side + 1 for proper range inclusive of the last valid start index
        self.x_limit = self.dim[0] - self.pixels_per_side
        self.y_limit = self.dim[1] - self.pixels_per_side

        if self.x_limit < 0 or self.y_limit < 0:
            raise ValueError(
                "pixels_per_side cannot be larger than the dark image dimensions."
            )

    def sample_dark_image_pattern(self) -> torch.Tensor:
        """Convenience function to sample dark image pattern of the desired shape

        Args:
            device (Tuple[str, torch.device], optional): Device to use for EMCCD noise generation. Defaults to "cpu".

        Returns:
            torch.Tensor: Dark image based on input pattern
        """
        _x = int(torch.rand(1) * (self.x_limit + 1))
        _y = int(torch.rand(1) * (self.y_limit + 1))
        return self.dark_image[
            _x : _x + self.pixels_per_side, _y : _y + self.pixels_per_side
        ].to(self.device, non_blocking=True)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Add sampled dark image pattern to input.

        Args:
            image (torch.Tensor): Input image stack.

        Returns:
            torch.Tensor: Input with dark image patterning added.
        """
        dark_pattern = self.sample_dark_image_pattern()
        return image + dark_pattern
