"""Synthetic helix dataset and visualisation helpers.

The dataset is a noisy 3D helix of shape ``(N, L, 3)`` where ``N`` is the number
of samples and ``L`` the number of residues (points) along the helix. Each sample
is the same underlying helix perturbed by small Gaussian jitter, then normalised
to zero mean and unit variance per coordinate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import DataConfig


@dataclass
class NormStats:
    """Per-coordinate normalisation statistics, shape ``(1, 1, 3)`` each.

    Kept alongside the data so that generated samples can be mapped back to the
    original coordinate space via :meth:`denormalize`.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std.to(x.device) + self.mean.to(x.device)

    def to(self, device: torch.device | str) -> NormStats:
        return NormStats(self.mean.to(device), self.std.to(device))


def generate_helix_data(
    config: DataConfig,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, NormStats]:
    """Generate a batch of noisy, normalised 3D helices.

    Args:
        config: Dataset configuration (sample count, residues, noise level).
        device: Device on which to allocate the tensors.
        generator: Optional RNG for reproducible jitter.

    Returns:
        A tuple ``(helices, stats)`` where ``helices`` has shape
        ``(num_samples, num_residues, 3)`` and ``stats`` holds the mean/std used
        to normalise it.
    """
    angles = torch.linspace(0.0, config.max_angle, config.num_residues)
    single_helix = torch.stack(
        [
            torch.tensor([math.sin(a), math.cos(a), a], dtype=torch.float32)
            for a in angles.tolist()
        ]
    )  # (L, 3)

    base = single_helix.unsqueeze(0).expand(config.num_samples, -1, -1)  # (N, L, 3)
    noise = torch.randn(base.shape, generator=generator) * config.noise_std
    helices = (base + noise).to(device)

    mean = helices.mean(dim=(0, 1), keepdim=True)  # (1, 1, 3)
    std = helices.std(dim=(0, 1), keepdim=True)  # (1, 1, 3)
    stats = NormStats(mean=mean, std=std)
    return stats.normalize(helices), stats


def show_helix(coords: torch.Tensor, ax=None, title: str | None = None):
    """Plot a single helix ``(L, 3)`` as a 3D backbone line with residue points.

    Importing matplotlib lazily keeps it an optional dependency for training.
    """
    import matplotlib.pyplot as plt

    coords = coords.detach().cpu()
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]

    if ax is None:
        ax = plt.figure(figsize=(5, 5)).add_subplot(projection="3d")
    ax.plot(x, y, z, "-", lw=1, alpha=0.7)  # backbone in residue order
    ax.scatter(x, y, z, s=20)  # the residues themselves
    if title:
        ax.set_title(title)
    return ax
