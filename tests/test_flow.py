import torch
from torch import nn

from protein_flow.config import Config, DataConfig, ModelConfig, SampleConfig, TrainConfig
from protein_flow.data import generate_helix_data
from protein_flow.flow import FlowMatching
from protein_flow.model import VelocityPredictor
from protein_flow.helix_pipeline import HelixFlowPipeline


def test_interpolation_endpoints_and_velocity():
    flow = FlowMatching()
    x1 = torch.randn(5, 8, 3)
    t, xt, v_gt = flow.interpolate(x1)
    assert t.shape == (5, 1, 1)
    assert xt.shape == x1.shape
    # Ground-truth velocity is x1 - x0, so x0 = x1 - v_gt recovers the noise, and
    # xt must equal t*x1 + (1-t)*x0 exactly.
    x0 = x1 - v_gt
    assert torch.allclose(xt, t * x1 + (1 - t) * x0, atol=1e-5)


def test_sample_shape():
    flow = FlowMatching()
    model = VelocityPredictor.from_config(ModelConfig(hidden_dim=16, num_blocks=1))
    out = flow.sample(model, num_samples=3, num_residues=10, num_steps=5, device="cpu")
    assert out.shape == (3, 10, 3)


def _tiny_config() -> Config:
    return Config(
        data=DataConfig(num_samples=32, num_residues=10),
        model=ModelConfig(hidden_dim=16, num_blocks=1),
        train=TrainConfig(num_steps=50, log_every=25),
        sample=SampleConfig(num_samples=4, num_residues=10, num_steps=10),
    )


def test_pipeline_train_sample_and_checkpoint(tmp_path):
    pipeline = HelixFlowPipeline(_tiny_config(), device="cpu")
    pipeline.train()
    samples = pipeline.sample()
    assert samples.shape == (4, 10, 3)

    ckpt = tmp_path / "model.pt"
    pipeline.save(ckpt)

    reloaded = HelixFlowPipeline.load(ckpt, device="cpu")
    # Same architecture and stats restored.
    assert reloaded.model.num_parameters() == pipeline.model.num_parameters()
    assert torch.allclose(reloaded.norm_stats.mean, pipeline.norm_stats.mean)


def test_training_reduces_loss():
    """A short run should still drive the loss below the untrained baseline."""
    pipeline = HelixFlowPipeline(_tiny_config(), device="cpu")
    x1, _ = generate_helix_data(pipeline.config.data)
    t, xt, v_gt = pipeline.flow.interpolate(x1)
    baseline = nn.MSELoss()(pipeline.model(xt, t), v_gt).item()

    pipeline.train()
    t, xt, v_gt = pipeline.flow.interpolate(x1)
    trained = nn.MSELoss()(pipeline.model(xt, t), v_gt).item()
    assert trained < baseline
