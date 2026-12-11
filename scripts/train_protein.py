"""Train the flow-matching model on CATH backbones and write the result figures.

Usage::

    python scripts/train_protein.py --cache data/cath_ca_S40.npz --steps 30000 \
        --out runs/protein --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="data/cath_ca_S40.npz",
                        help="npz cache from protein_flow.cath.build_cache")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--residues", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/protein")
    parser.add_argument("--num-eval-samples", type=int, default=1024,
                        help="backbones generated for the FINAL evaluation and figures")
    parser.add_argument("--sample-steps", type=int, default=200,
                        help="Euler steps per generated backbone")
    parser.add_argument("--evals", type=int, default=6,
                        help="periodic evaluations during training (0 to disable)")
    parser.add_argument("--eval-samples", type=int, default=128,
                        help="backbones per periodic evaluation")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    from protein_flow.protein_config import protein_config
    from protein_flow.protein_data import load_protein_dataset
    from protein_flow.protein_pipeline import ProteinFlowPipeline

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = protein_config(num_residues=args.residues)
    cfg = replace(
        cfg,
        train=replace(
            cfg.train,
            num_steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            eval_every=(args.steps // args.evals) if args.evals else 0,
            eval_num_samples=args.eval_samples,
            checkpoint_every=max(1, args.steps // 3),
        ),
        sample=replace(cfg.sample, num_residues=args.residues,
                       num_steps=args.sample_steps),
        protein_data=replace(cfg.protein_data, cache_path=args.cache,
                             num_residues=args.residues),
    )

    device = args.device
    dataset = load_protein_dataset(
        args.cache,
        num_residues=args.residues,
        augment_rotation=cfg.protein_data.augment_rotation,
        device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
        holdout_fraction=cfg.protein_data.holdout_fraction,
    )

    pipeline = ProteinFlowPipeline(cfg, device=device, dataset=dataset)
    pipeline.train(log_path=out / "history.jsonl", checkpoint_dir=out / "checkpoints")
    pipeline.save(out / "model.pt")

    # ---- evaluation against held-out real backbones ---------------------- #
    logging.info("Sampling %d backbones for evaluation", args.num_eval_samples)
    generated = pipeline.sample(num_samples=args.num_eval_samples).cpu()
    reference = dataset.reference_crops(args.num_eval_samples, seed=1234, holdout=True)

    from protein_flow.metrics import comparison_table, summarise
    from protein_flow.render import render_all

    table = comparison_table(generated, reference)
    print("\n" + table)
    (out / "metrics.txt").write_text(table + "\n")
    (out / "metrics.json").write_text(
        json.dumps(
            {"generated": summarise(generated), "reference": summarise(reference)},
            indent=2,
        )
    )

    torch.save({"generated": generated, "reference": reference}, out / "samples.pt")
    paths = render_all(generated, reference, out_dir=out / "figures")
    for p in paths:
        logging.info("wrote %s", p)

    from protein_flow.pdb_io import write_pdbs

    written = write_pdbs(generated, out / "pdb", prefix="generated", limit=16)
    logging.info("wrote %d PDB files to %s", len(written), out / "pdb")


if __name__ == "__main__":
    main()
