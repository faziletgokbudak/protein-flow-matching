import torch

from protein_flow.config import ModelConfig
from protein_flow.model import VelocityPredictor, apply_rope, rotate_half


def test_forward_shape():
    """Four atoms per residue in, the same shape out."""
    model = VelocityPredictor.from_config(ModelConfig(hidden_dim=32, num_blocks=2))
    xt = torch.randn(4, 12, 4, 3)
    t = torch.rand(4, 1, 1, 1)
    out = model(xt, t)
    assert out.shape == (4, 12, 4, 3)


def test_ca_trace_shape_still_works():
    """A bare C-alpha trace round-trips when the config asks for one atom."""
    cfg = ModelConfig(hidden_dim=32, num_blocks=1, atoms_per_residue=1)
    model = VelocityPredictor.from_config(cfg)
    out = model(torch.randn(4, 12, 3), torch.rand(4, 1, 1))
    assert out.shape == (4, 12, 3)


def test_rope_equivalence():
    """The compact ``rotate_half(x*sin)`` equals canonical ``rotate_half(x)*sin``.

    This holds because the cos/sin tables duplicate their halves, so both sin
    halves are identical.
    """
    from protein_flow.model import RotaryEmbedding

    rope = RotaryEmbedding(dim=16)
    cos, sin = rope(seq_len=7, device=torch.device("cpu"))
    x = torch.randn(2, 7, 16)

    compact = apply_rope(x, cos, sin)
    canonical = (x * cos) + rotate_half(x) * sin
    assert torch.allclose(compact, canonical, atol=1e-6)


def test_param_count_positive():
    model = VelocityPredictor.from_config(ModelConfig())
    assert model.num_parameters() > 0
