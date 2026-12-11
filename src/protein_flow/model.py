"""Transformer velocity predictor with rotary position embeddings (RoPE).

The network maps a noisy set of coordinates ``x_t`` and a scalar time ``t`` to a
predicted velocity field of the same shape ``(N, L, 3)``. The architecture is a
stack of pre-norm transformer blocks; positional information is injected purely
through RoPE, applied per attention head.

Time conditioning comes in two flavours, selected by ``ModelConfig``:

``time_embed_dim == 0``
    The original behaviour: the raw scalar ``t`` is concatenated to every token
    and mixed back down with one linear layer. Cheap, but it gives the network a
    single number to work with out of a 128-wide representation.
``time_embed_dim > 0``
    A sinusoidal embedding of ``t`` is passed through a small MLP and **added**
    to every token, the standard conditioning for diffusion and flow models. It
    gives the network a high-frequency, well-separated representation of time,
    which matters here because the velocity field changes character sharply
    between ``t=0`` (pure noise) and ``t=1`` (a folded backbone).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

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


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of a time scalar, as used by diffusion models.

    Args:
        t: Times in ``[0, 1]``, any shape broadcastable to ``(N,)``.
        dim: Output width (must be even).

    Returns:
        Tensor of shape ``(N, dim)``.
    """
    t = t.reshape(-1).float()
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device).float() / half
    )
    args = t[:, None] * freqs[None] * 1000.0
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class SelfAttention(nn.Module):
    """Multi-head, full (bidirectional) self-attention with RoPE on Q and K.

    With ``num_heads == 1`` this is the original single-head layer; RoPE is
    applied over the whole hidden dimension in that case, and per head
    otherwise.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 1, dropout: float = 0.0):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim {hidden_dim} must be divisible by num_heads {num_heads}"
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout

        self.Q = nn.Linear(hidden_dim, hidden_dim)
        self.K = nn.Linear(hidden_dim, hidden_dim)
        self.V = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim) if num_heads > 1 else nn.Identity()

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        n, length, _ = x.shape
        return x.view(n, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q, k, v = self.Q(x), self.K(x), self.V(x)

        if self.num_heads == 1:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
            return self.out(torch.softmax(scores, dim=-1) @ v)

        q, k, v = self._split(q), self._split(k), self._split(v)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        dropout_p = self.dropout if self.training else 0.0
        if hasattr(F, "scaled_dot_product_attention"):
            attn = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        else:  # torch < 2.0
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            weights = torch.softmax(scores, dim=-1)
            if dropout_p:
                weights = F.dropout(weights, p=dropout_p)
            attn = weights @ v
        n, _, length, _ = attn.shape
        merged = attn.transpose(1, 2).contiguous().view(n, length, self.hidden_dim)
        return self.out(merged)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: attention + feed-forward, both residual."""

    def __init__(self, hidden_dim: int, num_heads: int = 1, dropout: float = 0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.attention = SelfAttention(hidden_dim, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # tokens x are of shape (N, L, hidden_dim)
        x = x + self.attention(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class VelocityPredictor(nn.Module):
    """Predicts the flow-matching velocity field for coordinates ``x_t``."""

    def __init__(
        self,
        hidden_dim: int,
        num_blocks: int,
        rope_base: float = 10000.0,
        num_heads: int = 1,
        time_embed_dim: int = 0,
        dropout: float = 0.0,
        atoms_per_residue: int = 1,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.time_embed_dim = time_embed_dim
        self.atoms_per_residue = atoms_per_residue
        feature_dim = 3 * atoms_per_residue

        self.input_proj_layer = nn.Linear(feature_dim, hidden_dim)
        self.output_proj_layer = nn.Linear(hidden_dim, feature_dim)

        if time_embed_dim > 0:
            self.time_mlp = nn.Sequential(
                nn.Linear(time_embed_dim, 4 * hidden_dim),
                nn.SiLU(),
                nn.Linear(4 * hidden_dim, hidden_dim),
            )
            self.time_merger = None
        else:
            self.time_mlp = None
            self.time_merger = nn.Linear(hidden_dim + 1, hidden_dim)

        rope_dim = hidden_dim // num_heads
        self.rope = RotaryEmbedding(rope_dim, base=rope_base)
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(hidden_dim, num_heads=num_heads, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim) if time_embed_dim > 0 else nn.Identity()

        # A zero-initialised output layer makes the field start at zero, so the
        # first sampling steps do not throw the trajectory off course.
        if time_embed_dim > 0:
            nn.init.zeros_(self.output_proj_layer.weight)
            nn.init.zeros_(self.output_proj_layer.bias)

    @classmethod
    def from_config(cls, config: ModelConfig) -> VelocityPredictor:
        return cls(
            hidden_dim=config.hidden_dim,
            num_blocks=config.num_blocks,
            rope_base=config.rope_base,
            num_heads=config.num_heads,
            time_embed_dim=config.time_embed_dim,
            dropout=config.dropout,
            atoms_per_residue=config.atoms_per_residue,
        )

    def forward(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict velocity.

        Args:
            xt: Noisy coordinates, ``(N, L, 3)`` for a C-alpha trace or
                ``(N, L, A, 3)`` for a backbone of ``A`` atoms per residue.
            t: Time, broadcastable to ``(N, 1, ...)``.

        Returns:
            Predicted velocity, the same shape as ``xt``.
        """
        shape = xt.shape
        if xt.ndim == 4:  # (N, L, A, 3) -> (N, L, A*3)
            xt = xt.reshape(shape[0], shape[1], -1)

        h = self.input_proj_layer(xt)  # -> (N, L, hidden_dim)

        if self.time_mlp is not None:
            temb = self.time_mlp(timestep_embedding(t, self.time_embed_dim))
            h = h + temb[:, None, :]  # broadcast over residues
        else:
            t_full = t.reshape(-1, 1, 1).expand(-1, xt.shape[1], 1)
            h = self.time_merger(torch.cat((h, t_full), dim=-1))

        cos, sin = self.rope(xt.shape[1], device=xt.device)
        for block in self.transformer_blocks:
            h = block(h, cos, sin)

        out = self.output_proj_layer(self.final_norm(h))
        return out.reshape(shape)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
