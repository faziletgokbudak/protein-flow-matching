"""Helix Flow Matching: a flow-matching generative model for 3D helices.

A compact, from-scratch implementation of rectified flow with a RoPE transformer
velocity field, trained to generate 3D helix backbones of shape ``(N, L, 3)``.
"""

from .config import Config, DataConfig, ModelConfig, SampleConfig, TrainConfig
from .data import NormStats, generate_helix_data, show_helix
from .flow import FlowMatching
from .model import VelocityPredictor
from .pipeline import HelixFlowPipeline

__version__ = "0.1.0"

__all__ = [
    "Config",
    "DataConfig",
    "FlowMatching",
    "HelixFlowPipeline",
    "ModelConfig",
    "NormStats",
    "SampleConfig",
    "TrainConfig",
    "VelocityPredictor",
    "generate_helix_data",
    "show_helix",
]
