"""Transformer velocity predictor with rotary position embeddings (RoPE).

The network maps a noisy set of coordinates ``x_t`` and a scalar time ``t`` to a
predicted velocity field of the same shape ``(N, L, 3)``. The architecture is a
stack of pre-norm transformer blocks with single-head self-attention; positional
information is injected purely through RoPE.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .config import ModelConfig


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the two halves of the last dimension: ``[a, b] -> [-b, a]``."""
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to ``x`` given precomputed cos/sin tables."""
    return (x * cos) + rotate_half(x * sin)


class RotaryEmbedding(nn.Module):
    """Precomputes the cos/sin tables used by :func:`apply_rope`."""

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "RoPE needs an even dimension"
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)  # (dim/2,), moves with .to(device)

    def forward(self, seq_len: int, device: torch.device):
        pos = torch.arange(seq_len, device=device).float()  # (L,)
        freqs = torch.outer(pos, self.inv_freq.to(device))  # (L, dim/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (L, dim)
        return emb.cos(), emb.sin()


class SelfAttention(nn.Module):
    """Single-head, full (bidirectional) self-attention with RoPE on Q and K."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.Q = nn.Linear(hidden_dim, hidden_dim)
        self.K = nn.Linear(hidden_dim, hidden_dim)
        self.V = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q = self.Q(x)
        k = self.K(x)
        v = self.V(x)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
        attn = torch.softmax(scores, dim=-1)
        return attn @ v


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: attention + feed-forward, both residual."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.SiLU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.attention = SelfAttention(hidden_dim=hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # tokens x are of shape (N, L, hidden_dim)
        x = x + self.attention(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class VelocityPredictor(nn.Module):
    """Predicts the flow-matching velocity field for coordinates ``x_t``."""

    def __init__(self, hidden_dim: int, num_blocks: int, rope_base: float = 10000.0):
        super().__init__()
        self.input_proj_layer = nn.Linear(3, hidden_dim)
        self.output_proj_layer = nn.Linear(hidden_dim, 3)
        self.time_merger = nn.Linear(hidden_dim + 1, hidden_dim)

        self.rope = RotaryEmbedding(hidden_dim, base=rope_base)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(hidden_dim=hidden_dim) for _ in range(num_blocks)]
        )

    @classmethod
    def from_config(cls, config: ModelConfig) -> VelocityPredictor:
        return cls(
            hidden_dim=config.hidden_dim,
            num_blocks=config.num_blocks,
            rope_base=config.rope_base,
        )

    def forward(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict velocity.

        Args:
            xt: Noisy coordinates, shape ``(N, L, 3)``.
            t: Time, shape ``(N, 1, 1)``, broadcast across residues.

        Returns:
            Predicted velocity, shape ``(N, L, 3)``.
        """
        t = t.repeat((1, xt.shape[1], 1))  # (N, 1, 1) -> (N, L, 1)
        proj_xt = self.input_proj_layer(xt)  # (N, L, 3) -> (N, L, hidden_dim)
        proj_xt = torch.cat((proj_xt, t), dim=-1)  # (N, L, hidden_dim + 1)
        proj_xt = self.time_merger(proj_xt)  # -> (N, L, hidden_dim)

        cos, sin = self.rope(xt.shape[1], device=xt.device)
        for block in self.transformer_blocks:
            proj_xt = block(proj_xt, cos, sin)

        return self.output_proj_layer(proj_xt)  # (N, L, hidden_dim) -> (N, L, 3)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
