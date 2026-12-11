"""Interpolation, ODE sampling, and a full train/save/load round trip."""

from __future__ import annotations

import numpy as np
import torch
from test_metrics import ALPHA, build_backbone
from torch import nn

from protein_flow.config import ModelConfig, smoke_config
from protein_flow.data import BackboneDataset
from protein_flow.flow import FlowMatching
from protein_flow.model import VelocityPredictor
from protein_flow.pipeline import FlowPipeline

RESIDUES = 16


def tiny_dataset(segments: int = 8, length: int = 40) -> BackboneDataset:
    """A handful of ideal helices, long enough to crop."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(segments):
        bb = build_backbone(length, *ALPHA).numpy()
        bb = bb + rng.normal(scale=0.05, size=bb.shape).astype(np.float32)
        out.append(bb.astype(np.float32))
    return BackboneDataset(out, num_residues=RESIDUES, device="cpu")


def test_interpolation_endpoints_and_velocity():
    flow = FlowMatching()
    x1 = torch.randn(5, 8, 4, 3)
    t, xt, v_gt = flow.interpolate(x1)
    assert t.shape == (5, 1, 1, 1)
    assert xt.shape == x1.shape
    # v_gt is x1 - x0, so x0 = x1 - v_gt recovers the noise and xt must equal
    # t*x1 + (1-t)*x0 exactly.
    x0 = x1 - v_gt
    assert torch.allclose(xt, t * x1 + (1 - t) * x0, atol=1e-5)


def test_sample_shape():
    flow = FlowMatching()
    model = VelocityPredictor.from_config(
        ModelConfig(hidden_dim=16, num_blocks=1, num_heads=2, time_embed_dim=16)
    )
    out = flow.sample(
        model, num_samples=3, num_residues=10, num_steps=5, device="cpu"
    )
    assert out.shape == (3, 10, 4, 3)


def test_pipeline_train_sample_and_checkpoint(tmp_path):
    cfg = smoke_config(num_residues=RESIDUES)
    pipeline = FlowPipeline(cfg, device="cpu", dataset=tiny_dataset())
    pipeline.train(checkpoint_dir=tmp_path)

    samples = pipeline.sample(num_samples=4)
    assert samples.shape == (4, RESIDUES, 4, 3)

    ckpt = tmp_path / "model.pt"
    pipeline.save(ckpt)
    reloaded = FlowPipeline.load(ckpt, device="cpu")
    assert reloaded.model.num_parameters() == pipeline.model.num_parameters()
    assert reloaded.norm_stats is not None
    assert torch.allclose(reloaded.norm_stats.std, pipeline.norm_stats.std)


def test_training_reduces_loss():
    """A short run should drive the loss below the untrained baseline."""
    cfg = smoke_config(num_residues=RESIDUES)
    dataset = tiny_dataset()
    pipeline = FlowPipeline(cfg, device="cpu", dataset=dataset)

    batch = dataset.sample_batch(16, generator=torch.Generator().manual_seed(0))
    t, xt, v_gt = pipeline.flow.interpolate(
        batch, generator=torch.Generator().manual_seed(1)
    )
    baseline = nn.MSELoss()(pipeline.model(xt, t), v_gt).item()

    pipeline.train(checkpoint_dir=None)
    trained = nn.MSELoss()(pipeline.model(xt, t), v_gt).item()
    assert trained < baseline


def test_sampling_is_deterministic_for_a_fixed_seed():
    cfg = smoke_config(num_residues=RESIDUES)
    pipeline = FlowPipeline(cfg, device="cpu", dataset=tiny_dataset())
    pipeline.prepare_data()
    a = pipeline.sample(num_samples=2, seed=7)
    b = pipeline.sample(num_samples=2, seed=7)
    assert torch.allclose(a, b)
