"""End-to-end pipeline tying together data, model, training and sampling."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn

from .config import Config
from .data import NormStats, generate_helix_data
from .flow import FlowMatching
from .model import VelocityPredictor
from .utils import get_device, seed_everything

logger = logging.getLogger(__name__)


class HelixFlowPipeline:
    """Trains a flow-matching model on synthetic helices and samples from it.

    Typical usage::

        pipeline = HelixFlowPipeline(Config())
        pipeline.train()
        samples = pipeline.sample()          # (N, L, 3) in real coordinates
        pipeline.save("checkpoints/helix.pt")
    """

    def __init__(self, config: Config | None = None, device: str | None = None):
        self.config = config or Config()
        self.device = get_device(device)
        self.flow = FlowMatching()

        self.model = VelocityPredictor.from_config(self.config.model).to(self.device)
        self.norm_stats: NormStats | None = None

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train(self) -> VelocityPredictor:
        """Train the velocity predictor and return it.

        A fresh flow-matching interpolation is drawn every step (crucial: the
        network must see many noise/data pairs, not a single fixed one).
        """
        cfg = self.config
        seed_everything(cfg.train.seed)

        x1, self.norm_stats = generate_helix_data(cfg.data, device=self.device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.train.learning_rate)

        logger.info(
            "Training on %s | %d params | device=%s",
            tuple(x1.shape),
            self.model.num_parameters(),
            self.device,
        )

        self.model.train()
        for step in range(cfg.train.num_steps):
            t, xt, v_gt = self.flow.interpolate(x1)

            optimizer.zero_grad()
            pred_v = self.model(xt, t)
            loss = criterion(pred_v, v_gt)
            loss.backward()
            optimizer.step()

            if step % cfg.train.log_every == 0:
                logger.info("step %5d | loss %.6f", step, loss.item())

        logger.info("Training complete.")
        return self.model

    # ------------------------------------------------------------------ #
    # Sampling
    # ------------------------------------------------------------------ #
    def sample(
        self,
        num_samples: int | None = None,
        num_residues: int | None = None,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        """Generate helices in real (denormalised) coordinate space.

        Returns:
            Tensor of shape ``(num_samples, num_residues, 3)``.
        """
        if self.norm_stats is None:
            raise RuntimeError("Call train() or load() before sample().")

        cfg = self.config.sample
        samples = self.flow.sample(
            self.model,
            num_samples=num_samples or cfg.num_samples,
            num_residues=num_residues or cfg.num_residues,
            num_steps=num_steps or cfg.num_steps,
            device=self.device,
        )
        return self.norm_stats.denormalize(samples)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        """Save model weights, config and normalisation stats to ``path``."""
        if self.norm_stats is None:
            raise RuntimeError("Nothing to save: train the pipeline first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "config": self.config.to_dict(),
                "norm_mean": self.norm_stats.mean.cpu(),
                "norm_std": self.norm_stats.std.cpu(),
            },
            path,
        )
        logger.info("Saved checkpoint to %s", path)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> HelixFlowPipeline:
        """Reconstruct a ready-to-sample pipeline from a checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        config = Config.from_dict(ckpt["config"])
        pipeline = cls(config=config, device=device)
        pipeline.model.load_state_dict(ckpt["model_state"])
        pipeline.model.to(pipeline.device)
        pipeline.norm_stats = NormStats(
            mean=ckpt["norm_mean"].to(pipeline.device),
            std=ckpt["norm_std"].to(pipeline.device),
        )
        logger.info("Loaded checkpoint from %s", path)
        return pipeline
