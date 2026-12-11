"""Configuration objects for the helix flow-matching pipeline.

All tunable hyper-parameters live here as immutable dataclasses so that a run is
fully described by a single ``Config`` object that can be logged, serialised, or
reconstructed from a checkpoint.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DataConfig:
    """Parameters controlling the synthetic helix dataset."""

    num_samples: int = 1000
    num_residues: int = 50
    #: Total sweep of the helix angle. ``4 * pi`` gives two full turns.
    max_angle: float = 4 * math.pi
    #: Standard deviation of the Gaussian jitter added to each sample.
    noise_std: float = 0.05


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyper-parameters for the velocity predictor.

    The defaults reproduce the original single-head, scalar-time-conditioned
    model used for the synthetic helix. ``num_heads`` and ``time_embed_dim``
    are what the protein configuration raises -- see
    :func:`~protein_flow.protein_config.protein_config`.
    """

    hidden_dim: int = 128
    num_blocks: int = 4
    rope_base: float = 10000.0
    #: Attention heads. RoPE is applied per head, so ``hidden_dim`` must divide.
    num_heads: int = 1
    #: Width of the sinusoidal time embedding. ``0`` keeps the original
    #: behaviour of concatenating the raw scalar ``t`` to every token.
    time_embed_dim: int = 0
    #: Dropout inside attention and the feed-forward block.
    dropout: float = 0.0
    #: Backbone atoms per residue. 1 is a bare C-alpha trace; 4 is the full
    #: N, CA, C, O backbone, giving the model 4 * 3 = 12 values per position.
    #: RoPE indexes residues either way, so sequence geometry is unchanged.
    atoms_per_residue: int = 1


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings."""

    num_steps: int = 5000
    learning_rate: float = 1e-3
    log_every: int = 500
    seed: int = 0


@dataclass(frozen=True)
class SampleConfig:
    """Settings for ODE sampling at generation time."""

    num_samples: int = 2000
    num_residues: int = 50
    #: Number of Euler integration steps from noise (t=0) to data (t=1).
    num_steps: int = 100


@dataclass(frozen=True)
class Config:
    """Top-level configuration aggregating every sub-config."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sample: SampleConfig = field(default_factory=SampleConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, JSON-serialisable dictionary of the config."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """Rebuild a ``Config`` from the dictionary produced by :meth:`to_dict`."""
        return cls(
            data=DataConfig(**data.get("data", {})),
            model=ModelConfig(**data.get("model", {})),
            train=TrainConfig(**data.get("train", {})),
            sample=SampleConfig(**data.get("sample", {})),
        )
