"""Figures comparing generated backbones against real CATH backbones.

Every figure puts generated and real side by side on identical axes, because
the claim being supported is always comparative: not "these numbers look
plausible" but "this distribution sits where the real one sits".

Colour follows one fixed scheme: a single blue ramp wherever colour encodes a
magnitude (position along the chain, density in a 2D histogram), and two
categorical hues -- blue for generated, orange for real -- wherever it encodes
identity. The pair is colour-vision-deficiency safe; the orange sits below 3:1
on white, so every figure that uses it also carries a legend or direct labels
and never leans on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .cath import CA_CA_DISTANCE, PEPTIDE_BOND
from .metrics import (
    backbone_bonds,
    ca_trace,
    consecutive_distances,
    is_full_backbone,
    phi_psi_omega,
    pseudo_bond_angles,
    pseudo_dihedrals,
    radius_of_gyration,
    secondary_structure_content,
)

# --- palette ---------------------------------------------------------------- #
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e4e4e4"

GENERATED = "#257de0"  # categorical slot 1, blue
REAL = "#f47230"  # categorical slot 2, orange

#: Sequential blue ramp, light -> dark (steps 100..700).
BLUE_RAMP = [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1",
    "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
    "#1757ac", "#0f4a96", "#0e3d7e",
]

#: Ideal local geometry, for orientation marks on the angle plots.
IDEAL_HELIX = (89.0, 50.0)  # C-alpha (tau, alpha) in degrees
IDEAL_STRAND = (124.0, -170.0)
#: Textbook backbone torsions, for marks on the Ramachandran plot.
RAMA_ALPHA_R = (-57.0, -47.0)   # right-handed alpha-helix
RAMA_BETA = (-120.0, 130.0)     # beta-sheet
RAMA_ALPHA_L = (57.0, 47.0)     # left-handed alpha-helix


def _blue_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)


def _style_axes(ax, title: str | None = None) -> None:
    """Recessive axes and grid; text in text inks, never a series colour."""
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(TEXT_SECONDARY)
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, pad=8)


# --------------------------------------------------------------------------- #
# Figure 1: backbone traces
# --------------------------------------------------------------------------- #
def render_backbone_grid(
    generated: torch.Tensor,
    reference: torch.Tensor | None = None,
    num: int = 5,
    out: str | Path | None = None,
    seed: int = 0,
):
    """Draw C-alpha traces, coloured N-terminus to C-terminus along the chain.

    With ``reference`` supplied the figure has two rows -- generated on top,
    real CATH backbones below -- drawn at the same scale so shape and
    compactness are directly comparable.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    rows = [("Generated", generated)]
    if reference is not None:
        rows.append(("CATH (real)", reference))

    cmap = _blue_cmap()
    fig = plt.figure(figsize=(2.3 * num, 2.5 * len(rows)), facecolor=SURFACE)

    # Choose the structures first, then set one shared half-extent from exactly
    # those. Taking it from the whole set instead lets a single outsized
    # outlier shrink every drawn backbone to a speck.
    rng = np.random.default_rng(seed)
    chosen = [
        (label, rng.choice(len(coords), size=min(num, len(coords)), replace=False), coords)
        for label, coords in rows
    ]
    drawn = ca_trace(torch.cat([coords[picks] for _, picks, coords in chosen]))
    half = float((drawn - drawn.mean(dim=1, keepdim=True)).abs().max()) * 0.62

    for r, (label, picks, coords) in enumerate(chosen):
        for c, pick in enumerate(picks):
            ax = fig.add_subplot(len(rows), num, r * num + c + 1, projection="3d")
            trace = ca_trace(coords[pick][None])[0]
            xyz = (trace - trace.mean(dim=0)).detach().cpu().numpy()

            pts = xyz.reshape(-1, 1, 3)
            segments = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = Line3DCollection(
                segments,
                colors=cmap(np.linspace(0.15, 1.0, len(segments))),
                linewidth=2.4,
            )
            ax.add_collection3d(lc)

            ax.set_xlim(-half, half)
            ax.set_ylim(-half, half)
            ax.set_zlim(-half, half)
            ax.set_axis_off()
            ax.set_box_aspect((1, 1, 1))
            if c == 0:
                ax.text2D(
                    -0.04, 0.5, label,
                    transform=ax.transAxes, rotation=90,
                    va="center", ha="center",
                    color=TEXT_PRIMARY, fontsize=11,
                )

    fig.suptitle(
        f"Backbone traces (C-alpha), {generated.shape[1]} residues "
        "(colour runs N-terminus to C-terminus)",
        color=TEXT_PRIMARY, fontsize=12, y=0.99,
    )
    # 3D axes carry large default margins; pull the panels together so the
    # backbones, not the padding, fill the figure.
    fig.subplots_adjust(left=0.03, right=0.99, top=0.93, bottom=0.01,
                        wspace=-0.12, hspace=-0.08)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    return fig


# --------------------------------------------------------------------------- #
# Figure 2: metric distributions
# --------------------------------------------------------------------------- #
def render_metric_panel(
    generated: torch.Tensor,
    reference: torch.Tensor,
    out: str | Path | None = None,
):
    """Bond geometry, compactness and secondary structure, generated vs real.

    With a full N/CA/C/O backbone the peptide bond gets its own panel: it is
    the covalent link between residues and the sharpest single test of whether
    a generated chain is chemically a chain at all.
    """
    import matplotlib.pyplot as plt

    gen = generated.detach().float().cpu()
    ref = reference.detach().float().cpu()
    full = is_full_backbone(gen) and is_full_backbone(ref)

    panels = 4 if full else 3
    fig, axes = plt.subplots(1, panels, figsize=(4.3 * panels, 3.8), facecolor=SURFACE)
    series = ((gen, GENERATED, "Generated"), (ref, REAL, "CATH (real)"))
    k = 0

    # (a) consecutive C-alpha distance
    ax = axes[k]; k += 1
    _style_axes(ax, "Consecutive C-alpha distance")
    bins = np.linspace(2.5, 5.5, 90)
    for coords, colour, label in series:
        ax.hist(consecutive_distances(coords).flatten().numpy(), bins=bins,
                color=colour, alpha=0.75, label=label, zorder=3)
    _reference_line(ax, CA_CA_DISTANCE, f"{CA_CA_DISTANCE} A\n(canonical)")
    ax.set_xlabel("distance (A)", color=TEXT_SECONDARY, fontsize=9.5)
    ax.set_ylabel("residue pairs", color=TEXT_SECONDARY, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=TEXT_PRIMARY)

    # (b) peptide bond, only when N and C are present
    if full:
        ax = axes[k]; k += 1
        _style_axes(ax, "Peptide bond C-N")
        bins = np.linspace(1.0, 1.8, 90)
        for coords, colour, label in series:
            ax.hist(backbone_bonds(coords)["C-N"].flatten().numpy(), bins=bins,
                    color=colour, alpha=0.75, label=label, zorder=3)
        _reference_line(ax, PEPTIDE_BOND, f"{PEPTIDE_BOND} A\n(canonical)")
        ax.set_xlabel("distance (A)", color=TEXT_SECONDARY, fontsize=9.5)
        ax.set_ylabel("residue pairs", color=TEXT_SECONDARY, fontsize=9.5)
        ax.legend(frameon=False, fontsize=9.5, labelcolor=TEXT_PRIMARY)

    # (c) radius of gyration
    ax = axes[k]; k += 1
    _style_axes(ax, "Radius of gyration")
    rg = [radius_of_gyration(c).numpy() for c, _, _ in series]
    bins = np.linspace(min(r.min() for r in rg), max(r.max() for r in rg), 45)
    for values, (_, colour, label) in zip(rg, series):
        ax.hist(values, bins=bins, color=colour, alpha=0.75, label=label, zorder=3)
    ax.set_xlabel("Rg (A)", color=TEXT_SECONDARY, fontsize=9.5)
    ax.set_ylabel("backbones", color=TEXT_SECONDARY, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=TEXT_PRIMARY)

    # (d) secondary structure content
    ax = axes[k]
    title = "Secondary structure (DSSP)" if full else "Secondary structure (P-SEA)"
    _style_axes(ax, title)
    keys = ["helix", "strand", "coil"]
    content = [secondary_structure_content(c) for c, _, _ in series]
    x = np.arange(len(keys))
    width = 0.36
    for sign, (values, (_, colour, label)) in zip((-1, 1), zip(content, series)):
        vals = [values[key].mean() * 100 for key in keys]
        pos = x + sign * (width / 2 + 0.01)
        ax.bar(pos, vals, width, color=colour, label=label, zorder=3)
        for xi, v in zip(pos, vals):
            ax.text(xi, v + 1.2, f"{v:.0f}%", ha="center",
                    color=TEXT_PRIMARY, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([key.capitalize() for key in keys], color=TEXT_SECONDARY)
    ax.set_ylabel("% of residues", color=TEXT_SECONDARY, fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=TEXT_PRIMARY)

    fig.tight_layout()
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    return fig


def _reference_line(ax, value: float, label: str) -> None:
    """A dashed marker at a canonical value, labelled in the text ink."""
    ax.axvline(value, color=TEXT_SECONDARY, linestyle="--", linewidth=1.0, zorder=4)
    ax.annotate(label, xy=(value, ax.get_ylim()[1] * 0.96), xytext=(6, 0),
                textcoords="offset points", color=TEXT_SECONDARY,
                fontsize=8.5, va="top")


def render_angle_density(
    generated: torch.Tensor,
    reference: torch.Tensor,
    out: str | Path | None = None,
):
    """Backbone torsion density, generated vs real, on one shared colour scale.

    With a full N/CA/C/O backbone this is a genuine **Ramachandran plot** of
    phi against psi -- the standard way a structure's local geometry is judged.
    Real backbones occupy two basins, the right-handed alpha-helix near
    (-57, -47) and the beta-sheet region near (-120, +130), plus a sparse
    left-handed island. With only C-alpha positions it falls back to the
    pseudo bond angle and pseudo dihedral.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    gen = generated.detach().float().cpu()
    ref = reference.detach().float().cpu()
    full = is_full_backbone(gen) and is_full_backbone(ref)

    if full:
        def angles(c):
            t = phi_psi_omega(c)
            return t["phi"].flatten().numpy(), t["psi"].flatten().numpy()
        xlabel, ylabel = "phi (deg)", "psi (deg)"
        xbins = np.linspace(-180, 180, 140)
        ybins = np.linspace(-180, 180, 140)
        marks = [(RAMA_ALPHA_R, "alpha-R"), (RAMA_BETA, "beta"),
                 (RAMA_ALPHA_L, "alpha-L")]
        suptitle = "Ramachandran: backbone phi/psi density"
        xlim = (-180, 180)
    else:
        def angles(c):
            tau = pseudo_bond_angles(c)[:, : c.shape[1] - 3].flatten().numpy()
            return tau, pseudo_dihedrals(c).flatten().numpy()
        xlabel, ylabel = "pseudo bond angle tau (deg)", "pseudo dihedral alpha (deg)"
        xbins = np.linspace(0, 180, 100)
        ybins = np.linspace(-180, 180, 140)
        marks = [(IDEAL_HELIX, "ideal helix"), (IDEAL_STRAND, "ideal strand")]
        suptitle = "Local backbone conformation in tau-alpha space"
        xlim = (40, 180)

    panels = [("Generated", *angles(gen)), ("CATH (real)", *angles(ref))]
    counts = [np.histogram2d(a, b, bins=[xbins, ybins])[0] for _, a, b in panels]
    vmax = max(c.max() for c in counts)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE, sharey=True)
    cmap = _blue_cmap()
    mesh = None
    for ax, (label, _, _), count in zip(axes, panels, counts):
        _style_axes(ax, label)
        ax.grid(False)
        mesh = ax.pcolormesh(xbins, ybins, count.T, cmap=cmap,
                             norm=LogNorm(vmin=1, vmax=max(vmax, 2)), shading="auto")
        for (mx, my), name in marks:
            ax.plot(mx, my, "o", markersize=7, markerfacecolor="none",
                    markeredgecolor=TEXT_PRIMARY, markeredgewidth=1.4, zorder=5)
            ax.annotate(name, xy=(mx, my), xytext=(9, 6), textcoords="offset points",
                        color=TEXT_PRIMARY, fontsize=9, zorder=5)
        ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=9.5)
        ax.set_xlim(*xlim)

    axes[0].set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9.5)
    axes[0].set_ylim(-180, 180)
    axes[0].set_yticks([-180, -90, 0, 90, 180])

    cbar = fig.colorbar(mesh, ax=axes, fraction=0.035, pad=0.02)
    cbar.set_label("residues per bin (log scale)", color=TEXT_SECONDARY, fontsize=9.5)
    cbar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    cbar.outline.set_visible(False)

    fig.suptitle(suptitle, color=TEXT_PRIMARY, fontsize=12, y=1.0)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    return fig


def render_all(
    generated: torch.Tensor,
    reference: torch.Tensor,
    out_dir: str | Path = "assets",
) -> list[Path]:
    """Write all three figures and return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    out_dir = Path(out_dir)
    paths = []
    figures = [
        ("backbones.png", lambda p: render_backbone_grid(generated, reference, out=p)),
        ("metrics.png", lambda p: render_metric_panel(generated, reference, out=p)),
        ("angles.png", lambda p: render_angle_density(generated, reference, out=p)),
    ]
    if is_full_backbone(generated):
        from .cartoon import render_cartoon_grid

        figures.insert(
            0,
            (
                "cartoons.png",
                lambda p: render_cartoon_grid(generated, reference, out=p, count=6),
            ),
        )
    for name, fn in figures:
        path = out_dir / name
        fn(path)
        paths.append(path)
    return paths
