"""Command-line entry point for the synthetic-helix demo.

``python -m protein_flow ...`` trains and samples the toy 3D helix the project
started from. The protein model is trained with ``scripts/train_protein.py``.

Subcommands
-----------
train    Train a model and save a checkpoint.
sample   Load a checkpoint (or train fresh) and render a grid of generated helices.
"""

from __future__ import annotations

import argparse
import logging

from .config import Config
from .helix_pipeline import HelixFlowPipeline


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _build_config(args: argparse.Namespace) -> Config:
    base = Config()
    from dataclasses import replace

    return replace(
        base,
        train=replace(base.train, num_steps=args.num_steps, seed=args.seed),
    )


def cmd_train(args: argparse.Namespace) -> None:
    pipeline = HelixFlowPipeline(_build_config(args), device=args.device)
    pipeline.train()
    pipeline.save(args.checkpoint)


def cmd_sample(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    from .data import show_helix

    if args.checkpoint and _exists(args.checkpoint):
        pipeline = HelixFlowPipeline.load(args.checkpoint, device=args.device)
    else:
        pipeline = HelixFlowPipeline(_build_config(args), device=args.device)
        pipeline.train()
        if args.checkpoint:
            pipeline.save(args.checkpoint)

    samples = pipeline.sample(num_samples=args.num_grid)

    n = args.num_grid
    fig = plt.figure(figsize=(4 * n, 4))
    for i in range(n):
        ax = fig.add_subplot(1, n, i + 1, projection="3d")
        show_helix(samples[i], ax=ax, title=f"sample {i}")
    fig.tight_layout()

    if args.out:
        fig.savefig(args.out, dpi=130, bbox_inches="tight")
        print(f"Saved figure to {args.out}")
    else:
        plt.show()


def _exists(path: str) -> bool:
    from pathlib import Path

    return Path(path).exists()


def main() -> None:
    _configure_logging()
    parser = argparse.ArgumentParser(prog="protein_flow", description=__doc__)
    parser.add_argument("--device", default=None, help="cpu, cuda, or mps (auto if unset)")
    parser.add_argument("--num-steps", type=int, default=5000, help="training steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="checkpoints/helix.pt")

    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train and save a checkpoint")
    p_train.set_defaults(func=cmd_train)

    p_sample = sub.add_parser("sample", help="generate and plot helices")
    p_sample.add_argument("--num-grid", type=int, default=4, help="helices to render")
    p_sample.add_argument("--out", default=None, help="output image path (else show)")
    p_sample.set_defaults(func=cmd_sample)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
