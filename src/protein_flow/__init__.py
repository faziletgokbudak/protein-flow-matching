"""Flow matching for protein backbones, with a RoPE transformer velocity field.

A personal project: a compact, from-scratch implementation of rectified flow
that generates four-atom backbones -- N, CA, C, O -- of shape ``(N, L, 4, 3)``,
trained on CATH protein domains.

Entry points live in :mod:`protein_flow.pipeline`, :mod:`protein_flow.data` and
:mod:`protein_flow.cath`; figures in :mod:`protein_flow.render` and
:mod:`protein_flow.cartoon`.
"""

from .config import Config, DataConfig, ModelConfig, SampleConfig, TrainConfig, default_config
from .data import BackboneDataset, NormStats, load_dataset
from .flow import FlowMatching
from .model import VelocityPredictor
from .pipeline import FlowPipeline

__version__ = "0.3.0"

__all__ = [
    "BackboneDataset",
    "Config",
    "DataConfig",
    "FlowMatching",
    "FlowPipeline",
    "ModelConfig",
    "NormStats",
    "SampleConfig",
    "TrainConfig",
    "VelocityPredictor",
    "default_config",
    "load_dataset",
]
