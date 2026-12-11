"""Fixed-length protein backbone crops, with the normalisation proteins need.

Why not the per-coordinate normalisation used for the synthetic helix
-------------------------------------------------------------------
The helix dataset normalises each of x, y, z by its own mean and standard
deviation. For protein backbones that is the wrong transform, for two reasons:

1.  A deposited structure's **position and orientation are arbitrary** -- an
    artefact of crystallography and of how the file was written. The x/y/z
    marginals therefore carry no signal to learn, and their means are not a
    property of proteins at all.
2.  Scaling the three axes by *different* factors is an **anisotropic** map. It
    would stretch the molecule and destroy the one piece of geometry that is
    rigid and non-negotiable: the 3.80 A spacing between consecutive C-alpha
    atoms. A model trained in that space cannot produce a valid backbone.

So instead each crop is centred on its own centroid and divided by a **single
global scalar**, which is isotropic and leaves all bond lengths and angles
intact up to a uniform rescaling. This is represented with the existing
:class:`~protein_flow.data.NormStats` by setting the mean to zero and the standard
deviation to ``scale`` on all three axes, so the checkpoint format is unchanged.

Because the model is not SE(3)-equivariant, crops are also given a **uniformly
random 3D rotation** each time they are drawn. Without it the network spends
capacity memorising the orientations the PDB happens to contain.

The whole dataset is a few tens of megabytes, so it is held as one flat tensor
on the training device and crops are gathered by index arithmetic. Data loading
is then effectively free and needs no worker processes.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from .data import NormStats

logger = logging.getLogger(__name__)


def random_rotations(
    n: int,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Draw ``n`` rotation matrices uniformly from SO(3), shape ``(n, 3, 3)``.

    Uses the unit-quaternion parameterisation: a 4D standard normal normalised
    to the unit sphere is uniform on that sphere, and the quaternion-to-matrix
    map pushes that forward to the Haar (uniform) measure on SO(3).
    """
    q = torch.randn(n, 4, generator=generator, device=device)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        dim=1,
    )


class ProteinBackboneDataset:
    """Random fixed-length C-alpha crops from CATH domains.

    A batch is a ``(B, num_residues, 3)`` tensor of contiguous, gap-free
    backbone segments: centred, randomly rotated, and divided by the global
    scale.
    """

    def __init__(
        self,
        segments: list[np.ndarray],
        num_residues: int,
        scale: float | None = None,
        augment_rotation: bool = True,
        device: torch.device | str = "cpu",
        holdout_fraction: float = 0.05,
        seed: int = 0,
    ):
        usable = [s for s in segments if len(s) >= num_residues]
        if not usable:
            raise ValueError(f"No segment is at least {num_residues} residues long.")
        # (L, 3) is a C-alpha trace; (L, A, 3) carries A atoms per residue.
        self.atoms_per_residue = 1 if usable[0].ndim == 2 else usable[0].shape[1]

        # Split by segment, so a held-out backbone never also appears in training.
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(usable))
        n_hold = max(1, int(holdout_fraction * len(usable))) if holdout_fraction > 0 else 0
        self._holdout_idx = order[:n_hold]
        self._train_idx = order[n_hold:]
        self.all_segments = usable
        self.segments = [usable[i] for i in self._train_idx]

        self.num_residues = num_residues
        self.augment_rotation = augment_rotation
        self.device = torch.device(device)

        flat = np.concatenate(self.segments, axis=0)
        lengths = np.array([len(s) for s in self.segments], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])

        # (total_residues, 3) for a C-alpha trace, (total_residues, A, 3) for a
        # full backbone. Crop gathering is identical either way.
        self.flat = torch.from_numpy(np.ascontiguousarray(flat)).float().to(self.device)
        self.starts = torch.from_numpy(starts).to(self.device)
        self.lengths = torch.from_numpy(lengths).to(self.device)
        #: How many distinct crops each segment offers; used to weight sampling
        #: so that long domains are not under-represented.
        self.num_crops = (self.lengths - num_residues + 1).clamp_min(1)
        self._weights = (self.num_crops / self.num_crops.sum()).float()

        self.scale = self._compute_scale() if scale is None else float(scale)

    # ------------------------------------------------------------------ #
    # Normalisation
    # ------------------------------------------------------------------ #
    def _compute_scale(self, num_crops: int = 20000) -> float:
        """Global isotropic scale: std of centred coordinates over many crops."""
        gen = torch.Generator(device=self.device).manual_seed(0)
        crops = self._gather(num_crops, generator=gen)
        return float((crops - self._centroid(crops)).std())

    @property
    def norm_stats(self) -> NormStats:
        """Zero mean, isotropic ``scale`` std -- see the module docstring."""
        return NormStats(
            mean=torch.zeros(1, 1, 3),
            std=torch.full((1, 1, 3), self.scale),
        )

    # ------------------------------------------------------------------ #
    # Sampling
    # ------------------------------------------------------------------ #
    def _gather(self, batch_size: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Gather raw (uncentred, unscaled) crops in angstrom, shape ``(B, L, 3)``."""
        seg = torch.multinomial(self._weights, batch_size, replacement=True, generator=generator)
        span = self.num_crops[seg]
        frac = torch.rand(batch_size, device=self.device, generator=generator)
        offset = (frac * span.float()).long().clamp_max_(span - 1)
        base = self.starts[seg] + offset
        idx = base[:, None] + torch.arange(self.num_residues, device=self.device)[None, :]
        return self.flat[idx]

    @staticmethod
    def _centroid(crops: torch.Tensor) -> torch.Tensor:
        """Mean position of a crop, over residues and over atoms within them."""
        dims = tuple(range(1, crops.ndim - 1))
        return crops.mean(dim=dims, keepdim=True)

    def sample_batch(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Draw a normalised training batch.

        Shape is ``(B, num_residues, 3)`` for a C-alpha trace and
        ``(B, num_residues, A, 3)`` for a full backbone.
        """
        crops = self._gather(batch_size, generator=generator)
        crops = crops - self._centroid(crops)
        if self.augment_rotation:
            rot = random_rotations(batch_size, generator=generator, device=self.device)
            # Every atom of the residue turns with the same rotation, so the
            # rigid geometry inside the peptide plane is untouched.
            flat = crops.reshape(batch_size, -1, 3)
            crops = torch.bmm(flat, rot.transpose(1, 2)).reshape(crops.shape)
        return crops / self.scale

    def reference_crops(self, num: int, seed: int = 0, holdout: bool = False) -> torch.Tensor:
        """Real backbone crops in **angstrom**, centred but not rotated or scaled.

        These are the ground truth that generated samples are measured against.
        With ``holdout=True`` the crops come from segments excluded from
        training, which is what a fair comparison should use.
        """
        rng = np.random.default_rng(seed)
        pool = self._holdout_idx if holdout else self._train_idx
        if len(pool) == 0:
            raise ValueError("No held-out segments; construct with holdout_fraction > 0.")
        weights = np.array(
            [max(1, len(self.all_segments[i]) - self.num_residues + 1) for i in pool],
            dtype=np.float64,
        )
        weights /= weights.sum()
        picks = rng.choice(len(pool), size=num, p=weights)
        out = []
        for p in picks:
            seg = self.all_segments[pool[int(p)]]
            start = int(rng.integers(0, len(seg) - self.num_residues + 1))
            crop = seg[start : start + self.num_residues].astype(np.float32)
            axes = tuple(range(crop.ndim - 1))
            out.append(crop - crop.mean(axis=axes, keepdims=True))
        return torch.from_numpy(np.stack(out))

    def __len__(self) -> int:
        return len(self.segments)


def load_protein_dataset(
    cache_path: str | Path,
    num_residues: int,
    augment_rotation: bool = True,
    device: torch.device | str = "cpu",
    holdout_fraction: float = 0.05,
) -> ProteinBackboneDataset:
    """Build a :class:`ProteinBackboneDataset` from a cache built by ``cath.build_cache``."""
    from .cath import load_cache

    segments, atoms = load_cache(cache_path)
    ds = ProteinBackboneDataset(
        segments,
        num_residues=num_residues,
        augment_rotation=augment_rotation,
        device=device,
        holdout_fraction=holdout_fraction,
    )
    logger.info(
        "Protein dataset: %d train / %d held-out segments >= %d residues | "
        "atoms=%s | scale = %.3f A",
        len(ds.segments),
        len(ds._holdout_idx),
        num_residues,
        ",".join(atoms),
        ds.scale,
    )
    return ds
