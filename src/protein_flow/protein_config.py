"""Configuration for training on CATH protein backbones.

Collected here rather than changed in :mod:`protein_flow.config` so that the
synthetic-helix defaults, and anything reproduced from them, stay untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from .config import Config, ModelConfig, SampleConfig, TrainConfig


@dataclass(frozen=True)
class ProteinDataConfig:
    """Where the CATH backbones come from and how they are cropped."""

    #: ``"S40"`` (34,653 domains) or ``"S20"`` (15,043).
    cut: str = "S40"
    raw_dir: str = "data/cath"
    cache_path: str = "data/cath_bb_S40.npz"
    #: Residues per training crop. The model generates exactly this many.
    num_residues: int = 64
    #: Shortest segment worth caching; must be >= num_residues to be usable.
    min_segment_length: int = 50
    augment_rotation: bool = True
    holdout_fraction: float = 0.05


@dataclass(frozen=True)
class ProteinTrainConfig(TrainConfig):
    """Optimisation settings for the protein run.

    The helix model trained full-batch on 1,000 synthetic curves. CATH gives
    ~27,000 training segments and millions of distinct crops, so training is
    mini-batched with a warmup-then-cosine schedule, gradient clipping and an
    exponential moving average of the weights -- the EMA is what is sampled
    from, and it noticeably steadies flow-matching samples.
    """

    num_steps: int = 100_000
    learning_rate: float = 3e-4
    batch_size: int = 256
    weight_decay: float = 0.0
    warmup_steps: int = 1_000
    min_lr_fraction: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    log_every: int = 250
    eval_every: int = 5_000
    #: Backbones generated at each periodic evaluation. Each one costs a full
    #: ODE integration, so this is the main cost of evaluating mid-training.
    eval_num_samples: int = 128
    checkpoint_every: int = 10_000
    seed: int = 0


@dataclass(frozen=True)
class ProteinConfig(Config):
    """Top-level configuration for the protein pipeline."""

    # Re-declared so a bare ``ProteinConfig()`` still carries the protein
    # training fields (batch size, EMA, schedule) rather than the helix ones.
    train: ProteinTrainConfig = field(default_factory=ProteinTrainConfig)
    protein_data: ProteinDataConfig = field(default_factory=ProteinDataConfig)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProteinConfig":
        from .config import DataConfig

        return cls(
            data=DataConfig(**data.get("data", {})),
            model=ModelConfig(**data.get("model", {})),
            train=ProteinTrainConfig(**data.get("train", {})),
            sample=SampleConfig(**data.get("sample", {})),
            protein_data=ProteinDataConfig(**data.get("protein_data", {})),
        )


def protein_config(num_residues: int = 64, **overrides: Any) -> ProteinConfig:
    """Build the default protein configuration.

    The model is widened relative to the helix default and switched to
    multi-head attention with a sinusoidal time embedding. A jittered helix is
    a single mode that a small network can memorise; a 64-residue stretch of
    real backbone has to represent helices, sheets, their packing and the loops
    between them, which needs both the capacity and the sharper time
    conditioning. See :mod:`protein_flow.model` for what each flag changes.
    """
    cfg = ProteinConfig(
        model=ModelConfig(
            hidden_dim=256,
            num_blocks=8,
            num_heads=8,
            time_embed_dim=256,
            dropout=0.0,
            atoms_per_residue=4,
        ),
        train=ProteinTrainConfig(),
        sample=SampleConfig(num_samples=512, num_residues=num_residues, num_steps=200),
        protein_data=ProteinDataConfig(num_residues=num_residues),
    )
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


def smoke_config(num_residues: int = 32) -> ProteinConfig:
    """A tiny configuration used by the tests and for a fast end-to-end check."""
    cfg = protein_config(num_residues=num_residues)
    return replace(
        cfg,
        model=ModelConfig(
            hidden_dim=32, num_blocks=2, num_heads=4, time_embed_dim=32,
            atoms_per_residue=4,
        ),
        train=ProteinTrainConfig(
            num_steps=20,
            batch_size=8,
            warmup_steps=2,
            log_every=10,
            eval_every=0,
            checkpoint_every=0,
        ),
        sample=SampleConfig(num_samples=8, num_residues=num_residues, num_steps=10),
    )
