"""Rectified-flow (flow matching) interpolation and ODE sampling.

We use the straight-line (rectified) interpolant between a Gaussian noise sample
``x0`` at ``t=0`` and a data sample ``x1`` at ``t=1``::

    x_t = t * x1 + (1 - t) * x0

The ground-truth velocity is the time derivative of ``x_t``, which is constant
along each noise/data line::

    v = d(x_t)/dt = x1 - x0

The model regresses this velocity; sampling then integrates the learned ODE from
noise (t=0) to data (t=1) with explicit Euler steps.
"""

from __future__ import annotations

import torch

from .model import VelocityPredictor


class FlowMatching:
    """Stateless helper bundling the interpolation and sampling logic."""

    def interpolate(
        self, x1: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw noise, a random time, and form the interpolant and target velocity.

        Args:
            x1: A batch of data samples, shape ``(N, L, 3)``.
            generator: Optional RNG for reproducibility.

        Returns:
            ``(t, x_t, v_gt)`` where ``t`` has shape ``(N, 1, 1)`` and the others
            match the shape of ``x1``.
        """
        x0 = torch.randn(x1.shape, generator=generator, device=x1.device)  # noise
        t = torch.rand(x1.shape[0], device=x1.device).view(-1, 1, 1)  # (N, 1, 1) in [0, 1)

        x_t = t * x1 + (1 - t) * x0  # straight-line interpolation
        v_gt = x1 - x0  # constant target velocity along the line
        return t, x_t, v_gt

    @torch.no_grad()
    def sample(
        self,
        model: VelocityPredictor,
        num_samples: int,
        num_residues: int,
        num_steps: int,
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate samples by integrating the learned velocity ODE from t=0 to t=1.

        Returns coordinates in the *normalised* space; callers should apply the
        dataset :class:`~helix_flow.data.NormStats` to recover real coordinates.
        """
        was_training = model.training
        model.eval()

        xt = torch.randn(
            num_samples, num_residues, 3, generator=generator, device=device
        )
        dt = 1.0 / num_steps
        for step in range(num_steps):
            t_now = torch.full((num_samples, 1, 1), step / num_steps, device=device)
            pred_v = model(xt, t_now)
            xt = xt + pred_v * dt

        if was_training:
            model.train()
        return xt
