"""Flow matching for protein backbones, with a RoPE transformer velocity field.

A personal project: a compact, from-scratch implementation of rectified
flow that generates four-atom backbones -- N, CA, C, O -- of shape
``(N, L, 4, 3)``, trained on CATH protein domains. The synthetic 3D helix the
project started from is kept as a sanity target: it is the simplest curve the
same machinery can learn, and the tests use it.

Protein entry points live in :mod:`protein_flow.protein_pipeline`,
:mod:`protein_flow.protein_data` and :mod:`protein_flow.cath`; quality metrics in
:mod:`protein_flow.metrics` and figures in :mod:`protein_flow.render`.
"""

from .config import Config, DataConfig, ModelConfig, SampleConfig, TrainConfig
from .data import NormStats, generate_helix_data, show_helix
from .flow import FlowMatching
from .model import VelocityPredictor
from .helix_pipeline import HelixFlowPipeline
from .protein_config import ProteinConfig, ProteinDataConfig, protein_config
from .protein_data import ProteinBackboneDataset, load_protein_dataset
from .protein_pipeline import ProteinFlowPipeline

__version__ = "0.2.0"

__all__ = [
    "Config",
    "DataConfig",
    "FlowMatching",
    "HelixFlowPipeline",
    "ModelConfig",
    "NormStats",
    "ProteinBackboneDataset",
    "ProteinConfig",
    "ProteinDataConfig",
    "ProteinFlowPipeline",
    "SampleConfig",
    "TrainConfig",
    "VelocityPredictor",
    "generate_helix_data",
    "load_protein_dataset",
    "protein_config",
    "show_helix",
]
