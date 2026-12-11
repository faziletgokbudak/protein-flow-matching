"""The two figures the README shows.

Both put generated and real backbones side by side on identical axes, because
the claim being supported is comparative: not "these look plausible" but "this
sits where the real one sits".

Blue marks generated, orange marks real. The pair is colour-vision-deficiency
safe; orange sits below 3:1 on white, so every panel carries a legend or a
direct label and never leans on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .cath import CA_CA_DISTANCE
from .metrics import (
    consecutive_distances,
    radius_of_gyration,
    secondary_structure_content,
)

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e4e4e4"
GENERATED = "#257de0"
REAL = "#f47230"


def _style_axes(ax, title: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, pad=8)


def _histogram(ax, gen: np.ndarray, ref: np.ndarray, bins: int = 60) -> None:
    lo = float(min(gen.min(), ref.min()))
    hi = float(max(gen.max(), ref.max()))
    edges = np.linspace(lo, hi, bins)
    ax.hist(gen, bins=edges, color=GENERATED, alpha=0.75, label="Generated")
    ax.hist(ref, bins=edges, color=REAL, alpha=0.75, label="CATH (real)")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)


def render_metric_panel(
    generated: torch.Tensor,
    reference: torch.Tensor,
    out: str | Path = "metrics.png",
) -> Path:
    """Three panels: C-alpha spacing, compactness, secondary structure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    fig.patch.set_facecolor(SURFACE)

    _style_axes(axes[0], "Consecutive C-alpha distance")
    _histogram(
        axes[0],
        consecutive_distances(generated).flatten().numpy(),
        consecutive_distances(reference).flatten().numpy(),
    )
    axes[0].axvline(CA_CA_DISTANCE, color=TEXT_SECONDARY, lw=1, ls="--")
    axes[0].annotate(
        f"{CA_CA_DISTANCE:.2f} A\n(canonical)",
        xy=(CA_CA_DISTANCE, 0.92),
        xycoords=("data", "axes fraction"),
        xytext=(6, 0),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    axes[0].set_xlabel("distance (A)", color=TEXT_SECONDARY, fontsize=9)
    axes[0].set_ylabel("residue pairs", color=TEXT_SECONDARY, fontsize=9)

    _style_axes(axes[1], "Radius of gyration")
    _histogram(
        axes[1],
        radius_of_gyration(generated).numpy(),
        radius_of_gyration(reference).numpy(),
        bins=40,
    )
    axes[1].set_xlabel("Rg (A)", color=TEXT_SECONDARY, fontsize=9)
    axes[1].set_ylabel("backbones", color=TEXT_SECONDARY, fontsize=9)

    _style_axes(axes[2], "Secondary structure (DSSP)")
    gen_ss = secondary_structure_content(generated)
    ref_ss = secondary_structure_content(reference)
    names = ("helix", "strand", "coil")
    x = np.arange(len(names))
    for offset, ss, color, label in (
        (-0.2, gen_ss, GENERATED, "Generated"),
        (0.2, ref_ss, REAL, "CATH (real)"),
    ):
        heights = [ss[k].mean() * 100 for k in names]
        ax_bars = axes[2].bar(
            x + offset, heights, width=0.38, color=color, label=label
        )
        axes[2].bar_label(
            ax_bars, fmt="%.0f%%", color=TEXT_PRIMARY, fontsize=9, padding=2
        )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([n.capitalize() for n in names])
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("% of residues", color=TEXT_SECONDARY, fontsize=9)
    axes[2].legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)

    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return out


def render_all(
    generated: torch.Tensor,
    reference: torch.Tensor,
    out_dir: str | Path = "assets",
) -> list[Path]:
    """Write both figures and return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    from .cartoon import render_cartoon_grid

    out_dir = Path(out_dir)
    return [
        render_cartoon_grid(generated, reference, out=out_dir / "cartoons.png", count=6),
        render_metric_panel(generated, reference, out=out_dir / "metrics.png"),
    ]
