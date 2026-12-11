"""Train the flow-matching model on CATH protein backbones and sample from it.

Differences from :class:`~protein_flow.helix_pipeline.HelixFlowPipeline`, all forced by
moving from one synthetic curve to a real structural database:

*   **Mini-batching.** The helix pipeline kept its entire 1,000-sample dataset
    resident and took a gradient step on all of it each iteration. CATH offers
    millions of distinct crops, so batches are drawn fresh every step.
*   **Warmup then cosine decay**, gradient clipping, and an **EMA** of the
    weights. Samples are drawn from the EMA copy.
*   **Periodic evaluation** against held-out real backbones, so training can be
    judged on backbone geometry rather than on the regression loss alone.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from pathlib import Path

import torch
from torch import nn

from .data import NormStats
from .flow import FlowMatching
from .metrics import summarise
from .model import VelocityPredictor
from .protein_config import ProteinConfig, protein_config
from .protein_data import ProteinBackboneDataset, load_protein_dataset
from .utils import get_device, seed_everything

logger = logging.getLogger(__name__)


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for shadow, live in zip(self.shadow.parameters(), model.parameters()):
            shadow.lerp_(live.detach(), 1.0 - self.decay)
        for shadow, live in zip(self.shadow.buffers(), model.buffers()):
            shadow.copy_(live)


def lr_at(step: int, cfg) -> float:
    """Warmup to ``learning_rate``, then cosine decay to a fraction of it."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, cfg.num_steps - cfg.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    floor = cfg.min_lr_fraction
    return cfg.learning_rate * (floor + (1.0 - floor) * cosine)


class ProteinFlowPipeline:
    """Trains the velocity field on CATH C-alpha backbones and samples from it.

    Typical usage::

        pipeline = ProteinFlowPipeline(protein_config())
        pipeline.train()
        samples = pipeline.sample()      # (N, L, 3) in angstrom
        pipeline.save("checkpoints/protein.pt")
    """

    def __init__(
        self,
        config: ProteinConfig | None = None,
        device: str | None = None,
        dataset: ProteinBackboneDataset | None = None,
    ):
        self.config = config or protein_config()
        self.device = get_device(device)
        self.flow = FlowMatching()
        self.model = VelocityPredictor.from_config(self.config.model).to(self.device)
        self.dataset = dataset
        self.norm_stats: NormStats | None = None
        self.ema: EMA | None = None
        self.history: list[dict] = []

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    def prepare_data(self) -> ProteinBackboneDataset:
        """Load (downloading and caching if needed) the CATH backbone crops."""
        if self.dataset is not None:
            self.norm_stats = self.dataset.norm_stats
            return self.dataset

        pd = self.config.protein_data
        cache = Path(pd.cache_path)
        if not cache.exists():
            from .cath import build_cache, download_cath

            tarball = download_cath(cut=pd.cut, dest=pd.raw_dir)
            build_cache(tarball, cache, min_length=pd.min_segment_length)

        self.dataset = load_protein_dataset(
            cache,
            num_residues=pd.num_residues,
            augment_rotation=pd.augment_rotation,
            device=self.device,
            holdout_fraction=pd.holdout_fraction,
        )
        self.norm_stats = self.dataset.norm_stats
        return self.dataset

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train(
        self,
        log_path: str | Path | None = None,
        checkpoint_dir: str | Path = "checkpoints",
    ) -> VelocityPredictor:
        """Train the velocity predictor and return it.

        Periodic checkpoints go to ``checkpoint_dir``; pass the run
        directory to keep a run's artefacts together.
        """
        cfg = self.config.train
        seed_everything(cfg.seed)
        dataset = self.prepare_data()

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        criterion = nn.MSELoss()
        self.ema = EMA(self.model, cfg.ema_decay)

        logger.info(
            "Training on CATH %s | %d crops/step | %d residues | %s params | device=%s",
            self.config.protein_data.cut,
            cfg.batch_size,
            self.config.protein_data.num_residues,
            f"{self.model.num_parameters():,}",
            self.device,
        )

        self.model.train()
        running = 0.0
        started = time.time()

        for step in range(cfg.num_steps):
            lr = lr_at(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            x1 = dataset.sample_batch(cfg.batch_size)
            t, xt, v_gt = self.flow.interpolate(x1)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(self.model(xt, t), v_gt)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            optimizer.step()
            self.ema.update(self.model)

            running += loss.item()
            if (step + 1) % cfg.log_every == 0:
                mean_loss = running / cfg.log_every
                running = 0.0
                rate = (step + 1) / (time.time() - started)
                logger.info(
                    "step %6d/%d | loss %.5f | lr %.2e | %.1f steps/s",
                    step + 1,
                    cfg.num_steps,
                    mean_loss,
                    lr,
                    rate,
                )
                self.history.append({"step": step + 1, "loss": mean_loss, "lr": lr})

            if cfg.eval_every and (step + 1) % cfg.eval_every == 0:
                self._log_eval(step + 1)

            if cfg.checkpoint_every and (step + 1) % cfg.checkpoint_every == 0:
                self.save(Path(checkpoint_dir) / f"protein_step{step + 1}.pt")

        logger.info("Training complete in %.1f min", (time.time() - started) / 60)
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("\n".join(json.dumps(h) for h in self.history))
        return self.model

    @torch.no_grad()
    def _log_eval(self, step: int) -> None:
        """Sample a small batch and report backbone geometry against real data."""
        n = self.config.train.eval_num_samples
        gen = summarise(self.sample(num_samples=n))
        assert self.dataset is not None
        real = summarise(self.dataset.reference_crops(n, seed=step, holdout=True))
        peptide = (
            f" | C-N {gen['bond_C_N']:.3f} (real {real['bond_C_N']:.3f})"
            if "bond_C_N" in gen
            else ""
        )
        logger.info(
            "  eval @%d | CA-CA %.3f (real %.3f)%s | clash %.4f (real %.4f) | "
            "H/E %.0f/%.0f%% (real %.0f/%.0f%%) | Rg %.1f (real %.1f)",
            step,
            gen["ca_ca_mean"], real["ca_ca_mean"], peptide,
            gen["clash_fraction"], real["clash_fraction"],
            gen["pct_helix"], gen["pct_strand"], real["pct_helix"], real["pct_strand"],
            gen["radius_of_gyration"], real["radius_of_gyration"],
        )
        self.history.append({"step": step, "eval": gen, "eval_real": real})

    # ------------------------------------------------------------------ #
    # Sampling
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def sample(
        self,
        num_samples: int | None = None,
        num_residues: int | None = None,
        num_steps: int | None = None,
        use_ema: bool = True,
    ) -> torch.Tensor:
        """Generate backbones in **angstrom**, shape ``(num_samples, L, 3)``."""
        if self.norm_stats is None:
            raise RuntimeError("Call train() or load() before sample().")

        cfg = self.config.sample
        model = self.ema.shadow if (use_ema and self.ema is not None) else self.model
        samples = self.flow.sample(
            model,
            num_samples=num_samples or cfg.num_samples,
            num_residues=num_residues or cfg.num_residues,
            num_steps=num_steps or cfg.num_steps,
            device=self.device,
            atoms_per_residue=self.config.model.atoms_per_residue,
        )
        out = self.norm_stats.to(self.device).denormalize(samples)
        # Generated backbones are centred by construction; make it exact.
        dims = tuple(range(1, out.ndim - 1))
        return out - out.mean(dim=dims, keepdim=True)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        """Save weights, EMA weights, config and normalisation scale."""
        if self.norm_stats is None:
            raise RuntimeError("Nothing to save: train the pipeline first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "ema_state": self.ema.shadow.state_dict() if self.ema else None,
                "config": self.config.to_dict(),
                "norm_mean": self.norm_stats.mean.cpu(),
                "norm_std": self.norm_stats.std.cpu(),
                "history": self.history,
            },
            path,
        )
        logger.info("Saved checkpoint to %s", path)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "ProteinFlowPipeline":
        """Reconstruct a ready-to-sample pipeline from a checkpoint."""
        # The checkpoint stores a config dict alongside the tensors, so it has to
        # be unpickled fully. Newer torch defaults to weights_only=True and
        # older torch has no such argument at all.
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        config = ProteinConfig.from_dict(ckpt["config"])
        pipeline = cls(config=config, device=device)
        pipeline.model.load_state_dict(ckpt["model_state"])
        pipeline.model.to(pipeline.device)
        if ckpt.get("ema_state"):
            pipeline.ema = EMA(pipeline.model, config.train.ema_decay)
            pipeline.ema.shadow.load_state_dict(ckpt["ema_state"])
            pipeline.ema.shadow.to(pipeline.device)
        pipeline.norm_stats = NormStats(
            mean=ckpt["norm_mean"].to(pipeline.device),
            std=ckpt["norm_std"].to(pipeline.device),
        )
        pipeline.history = ckpt.get("history", [])
        logger.info("Loaded checkpoint from %s", path)
        return pipeline
