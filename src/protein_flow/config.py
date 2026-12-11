"""Configuration for training on CATH protein backbones.

Every tunable lives here as a frozen dataclass, so one :class:`Config` fully
describes a run and can be logged, serialised, or rebuilt from a checkpoint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any


@dataclass(frozen=True)
class DataConfig:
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
class ModelConfig:
    """Architecture hyper-parameters for the velocity predictor."""

    hidden_dim: int = 256
    num_blocks: int = 8
    rope_base: float = 10000.0
    #: Attention heads. RoPE is applied per head, so ``hidden_dim`` must divide.
    num_heads: int = 8
    #: Width of the sinusoidal time embedding. ``0`` falls back to
    #: concatenating the raw scalar ``t`` to every token.
    time_embed_dim: int = 256
    #: Dropout inside attention and the feed-forward block.
    dropout: float = 0.0
    #: Backbone atoms per residue: 4 is the full N, CA, C, O backbone, giving
    #: the model 4 * 3 = 12 values per position. RoPE indexes residues, so
    #: sequence position is encoded once per residue either way.
    atoms_per_residue: int = 4


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings.

    CATH gives ~27,000 training segments and millions of distinct crops, so
    training is mini-batched with a warmup-then-cosine schedule, gradient
    clipping and an exponential moving average of the weights. The EMA is what
    is sampled from, and it noticeably steadies flow-matching samples.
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
class SampleConfig:
    """Settings for ODE sampling at generation time."""

    num_samples: int = 512
    num_residues: int = 64
    #: Number of Euler integration steps from noise (t=0) to data (t=1).
    num_steps: int = 200


def _known(cls, values: dict[str, Any]) -> dict[str, Any]:
    """Keep only the keys ``cls`` declares, so an older checkpoint still loads."""
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in values.items() if k in allowed}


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
        stored = data.get("protein_data", data.get("data", {}))
        return cls(
            data=DataConfig(**_known(DataConfig, stored)),
            model=ModelConfig(**_known(ModelConfig, data.get("model", {}))),
            train=TrainConfig(**_known(TrainConfig, data.get("train", {}))),
            sample=SampleConfig(**_known(SampleConfig, data.get("sample", {}))),
        )


def default_config(num_residues: int = 64, **overrides: Any) -> Config:
    """The configuration the published results were produced with."""
    cfg = Config(
        data=DataConfig(num_residues=num_residues),
        model=ModelConfig(),
        train=TrainConfig(),
        sample=SampleConfig(num_residues=num_residues),
    )
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


def smoke_config(num_residues: int = 32) -> Config:
    """A tiny configuration used by the tests and for a fast end-to-end check."""
    return replace(
        default_config(num_residues=num_residues),
        model=ModelConfig(
            hidden_dim=32, num_blocks=2, num_heads=4, time_embed_dim=32,
            atoms_per_residue=4,
        ),
        train=TrainConfig(
            num_steps=20,
            batch_size=8,
            warmup_steps=2,
            log_every=10,
            eval_every=0,
            checkpoint_every=0,
        ),
        sample=SampleConfig(num_samples=8, num_residues=num_residues, num_steps=10),
    )
