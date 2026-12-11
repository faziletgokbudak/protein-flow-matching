import torch

from protein_flow.config import DataConfig
from protein_flow.data import generate_helix_data


def test_shapes_and_normalisation():
    cfg = DataConfig(num_samples=64, num_residues=20)
    x, stats = generate_helix_data(cfg)

    assert x.shape == (64, 20, 3)
    assert stats.mean.shape == (1, 1, 3)
    assert stats.std.shape == (1, 1, 3)

    # Normalised data is ~zero mean, ~unit std per coordinate.
    assert torch.allclose(x.mean(dim=(0, 1)), torch.zeros(3), atol=1e-5)
    assert torch.allclose(x.std(dim=(0, 1)), torch.ones(3), atol=1e-2)


def test_denormalize_roundtrip():
    cfg = DataConfig(num_samples=16, num_residues=10)
    x, stats = generate_helix_data(cfg)
    assert torch.allclose(stats.normalize(stats.denormalize(x)), x, atol=1e-5)


def test_reproducible_with_generator():
    cfg = DataConfig(num_samples=8, num_residues=10)
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    x1, _ = generate_helix_data(cfg, generator=g1)
    x2, _ = generate_helix_data(cfg, generator=g2)
    assert torch.allclose(x1, x2)
