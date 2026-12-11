"""Cartoon (ribbon) rendering of protein backbones, in matplotlib alone.

A C-alpha line trace shows where a chain goes; a cartoon shows what it *is* --
helices as coiled ribbons, strands as arrows, everything else as a thin tube.
That is the representation protein structures are normally read in, so it is
the fair way to look at generated backbones beside real ones.

Nothing here needs a molecular viewer. The chain is swept into a solid of
revolution-like tube, projected orthographically, and painted back-to-front:

1.  **Frames.** Each residue gets a tangent along the chain and a side vector
    from its own carbonyl, ``O - C``, projected perpendicular to the tangent.
    Consecutive carbonyls alternate by roughly 180 degrees, so each side vector
    is flipped when it opposes its predecessor; without that the ribbon would
    corkscrew once per residue.
2.  **Sweep.** Positions and frames are interpolated with a Catmull-Rom spline,
    then a cross-section is placed at every sample: a flat rectangle for helix
    and strand, a circle for coil, widening into a point for a strand's arrow.
3.  **Paint.** Quads between consecutive cross-sections are Lambert-shaded
    against a headlight, sorted by depth and drawn in one collection. Painting
    back-to-front is what makes the surface read as solid.

Colour runs N-terminus to C-terminus on PyMOL's ``spectrum`` ramp, the
convention in the structural-biology literature. It is a rainbow, so it is the
one place in this package where colour is not colour-vision-deficiency safe --
it encodes chain position, which the shape already shows, and never carries a
quantitative claim on its own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .metrics import assign_secondary_structure, is_full_backbone

# --- cross-section geometry (Angstrom) -------------------------------------- #
HELIX_WIDTH = 2.3
HELIX_THICK = 0.45
STRAND_WIDTH = 1.8
STRAND_THICK = 0.45
ARROW_WIDTH = 3.4
COIL_RADIUS = 0.32

SAMPLES_PER_RESIDUE = 8
SECTION_POINTS = 10

N_IDX, CA_IDX, C_IDX, O_IDX = 0, 1, 2, 3

# PyMOL's "spectrum": blue at the N-terminus through to red at the C-terminus.
SPECTRUM = (
    (0.00, (0.00, 0.00, 1.00)),
    (0.25, (0.00, 1.00, 1.00)),
    (0.50, (0.00, 1.00, 0.00)),
    (0.75, (1.00, 1.00, 0.00)),
    (1.00, (1.00, 0.00, 0.00)),
)


def spectrum_colors(n: int) -> np.ndarray:
    """``(n, 3)`` RGB running blue -> cyan -> green -> yellow -> red."""
    stops = np.array([s for s, _ in SPECTRUM])
    cols = np.array([c for _, c in SPECTRUM])
    t = np.linspace(0.0, 1.0, n)
    return np.stack(
        [np.interp(t, stops, cols[:, k]) for k in range(3)], axis=1
    )


# --------------------------------------------------------------------------- #
# Frames and spline
# --------------------------------------------------------------------------- #
def _unit(v: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.clip(n, 1e-8, None)


def ribbon_frames(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-residue ``(positions, side vectors)`` from a ``(L, 4, 3)`` backbone.

    The side vector is the carbonyl direction made perpendicular to the chain,
    with the sign of each one chosen to agree with the residue before it.
    """
    ca = coords[:, CA_IDX]
    tangent = _unit(np.gradient(ca, axis=0))

    carbonyl = coords[:, O_IDX] - coords[:, C_IDX]
    side = carbonyl - (carbonyl * tangent).sum(-1, keepdims=True) * tangent
    side = _unit(side)

    for i in range(1, len(side)):
        if float(side[i] @ side[i - 1]) < 0.0:
            side[i] = -side[i]
    return ca, side


def catmull_rom(points: np.ndarray, per_segment: int) -> np.ndarray:
    """Interpolate ``(L, D)`` control points, ``per_segment`` samples each."""
    padded = np.concatenate([points[:1], points, points[-1:]], axis=0)
    t = np.linspace(0.0, 1.0, per_segment, endpoint=False)[:, None]
    out = []
    for i in range(len(points) - 1):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        out.append(
            0.5
            * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
            )
        )
    out.append(points[-1][None, :])
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- #
# Cross-sections
# --------------------------------------------------------------------------- #
def _section_sizes(labels: np.ndarray, per_residue: int) -> np.ndarray:
    """``(S, 3)`` of half-width, half-thickness and roundness per sample."""
    n_res = len(labels)
    width = np.where(labels == "H", HELIX_WIDTH, 0.0)
    width = np.where(labels == "E", STRAND_WIDTH, width)
    width = np.where(labels == "C", COIL_RADIUS * 2, width)
    thick = np.where(labels == "C", COIL_RADIUS * 2, HELIX_THICK)
    thick = np.where(labels == "E", STRAND_THICK, thick)
    round_ = (labels == "C").astype(float)

    per_res = np.stack([width / 2, thick / 2, round_], axis=1)
    sizes = catmull_rom(per_res, per_residue)

    # Arrowheads: over the last residue of each strand the ribbon widens to the
    # barbs and then tapers to a point.
    strand = labels == "E"
    for end in np.flatnonzero(strand & ~np.roll(strand, -1)):
        if end == n_res - 1:
            lo = end * per_residue
            hi = len(sizes)
        else:
            lo, hi = end * per_residue, (end + 1) * per_residue
        ramp = np.linspace(0.0, 1.0, hi - lo)
        sizes[lo:hi, 0] = (ARROW_WIDTH / 2) * (1.0 - ramp) + 0.05 * ramp
        sizes[lo:hi, 2] = 0.0
    return np.clip(sizes, 0.03, None)


def _section(half_w: float, half_t: float, roundness: float) -> np.ndarray:
    """``(SECTION_POINTS, 2)`` outline in (side, normal) coordinates."""
    ang = np.linspace(0.0, 2 * np.pi, SECTION_POINTS, endpoint=False)
    ellipse = np.stack([np.cos(ang) * half_w, np.sin(ang) * half_t], axis=1)
    box = np.stack(
        [
            np.sign(np.cos(ang)) * half_w * np.minimum(1, abs(np.cos(ang)) * 4),
            np.sign(np.sin(ang)) * half_t * np.minimum(1, abs(np.sin(ang)) * 4),
        ],
        axis=1,
    )
    return roundness * ellipse + (1.0 - roundness) * box


def sweep(coords: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """``(S, SECTION_POINTS, 3)`` tube surface for one backbone."""
    ca, side = ribbon_frames(coords)
    path = catmull_rom(ca, SAMPLES_PER_RESIDUE)
    side_s = _unit(catmull_rom(side, SAMPLES_PER_RESIDUE))
    sizes = _section_sizes(labels, SAMPLES_PER_RESIDUE)

    n = min(len(path), len(side_s), len(sizes))
    path, side_s, sizes = path[:n], side_s[:n], sizes[:n]

    tangent = _unit(np.gradient(path, axis=0))
    side_s = _unit(side_s - (side_s * tangent).sum(-1, keepdims=True) * tangent)
    normal = _unit(np.cross(tangent, side_s))

    surface = np.empty((n, SECTION_POINTS, 3))
    for i in range(n):
        outline = _section(*sizes[i])
        surface[i] = (
            path[i]
            + outline[:, :1] * side_s[i]
            + outline[:, 1:] * normal[i]
        )
    return surface


# --------------------------------------------------------------------------- #
# Projection and painting
# --------------------------------------------------------------------------- #
def view_matrix(ca: np.ndarray) -> np.ndarray:
    """Rotation putting the chain's widest spread across the page."""
    centred = ca - ca.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    rot = vt
    if np.linalg.det(rot) < 0:
        rot[2] *= -1
    return rot


def _quads(surface: np.ndarray, colors: np.ndarray, rot: np.ndarray):
    """Shaded, depth-sorted screen-space quads for one swept tube."""
    pts = surface @ rot.T
    n_sec, n_pt, _ = pts.shape

    i0 = np.repeat(np.arange(n_sec - 1), n_pt)
    j0 = np.tile(np.arange(n_pt), n_sec - 1)
    j1 = (j0 + 1) % n_pt
    corners = np.stack(
        [pts[i0, j0], pts[i0, j1], pts[i0 + 1, j1], pts[i0 + 1, j0]], axis=1
    )

    normals = _unit(
        np.cross(
            corners[:, 1] - corners[:, 0],
            corners[:, 3] - corners[:, 0],
        )
    )
    light = _unit(np.array([0.35, 0.45, 1.0]))
    lambert = np.clip(normals @ light, 0.0, 1.0)
    shade = (0.32 + 0.68 * lambert)[:, None]

    base = colors[np.clip(i0, 0, len(colors) - 1)]
    rgb = np.clip(base * shade, 0.0, 1.0)

    depth = corners[:, :, 2].mean(axis=1)
    order = np.argsort(depth)
    return corners[order][:, :, :2], rgb[order], depth[order]


def cartoon_polys(
    coords: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Screen-space quads and their shaded colours for one backbone."""
    surface = sweep(coords, labels)
    colors = spectrum_colors(len(surface))
    rot = view_matrix(coords[:, CA_IDX])
    polys, rgb, _ = _quads(surface - coords[:, CA_IDX].mean(0), colors, rot)
    return polys, rgb


def paint(ax, polys: np.ndarray, rgb: np.ndarray, span: float) -> None:
    """Draw prepared quads on ``ax`` at a given half-extent, in Angstrom.

    Every cell in a figure is drawn at one shared ``span``, so a structure that
    looks bigger is bigger -- size stays comparable across the grid.
    """
    from matplotlib.collections import PolyCollection

    ax.add_collection(
        PolyCollection(
            polys,
            facecolors=rgb,
            edgecolors=rgb * 0.82,
            linewidths=0.12,
            antialiased=True,
        )
    )
    ax.set_xlim(-span, span)
    ax.set_ylim(-span * 0.62, span * 0.62)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_cartoon(ax, coords: np.ndarray, labels: np.ndarray) -> None:
    """Paint one backbone as a cartoon onto a 2D axes, scaled to itself."""
    polys, rgb = cartoon_polys(coords, labels)
    paint(ax, polys, rgb, float(np.abs(polys).max()) * 1.06)


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def _as_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _pick(coords: torch.Tensor, count: int) -> np.ndarray:
    """Indices spanning the batch's range of secondary-structure content.

    The same rule runs on both rows, so the generated row is not quietly shown
    at its best against an average real row: each shows its own 90th, ..., 10th
    percentile by fraction of residues in a helix or a strand.
    """
    labels = assign_secondary_structure(coords)
    structured = (labels != "C").mean(axis=1)
    order = np.argsort(-structured)
    quantiles = np.linspace(0.08, 0.75, count)
    slots = np.unique((quantiles * (len(order) - 1)).astype(int))
    return order[slots][:count]


def render_cartoon_grid(
    generated: torch.Tensor,
    reference: torch.Tensor | None = None,
    out: str | Path = "cartoons.png",
    count: int = 5,
    cell_inches: float = 2.5,
    row_labels: tuple[str, str] = ("Generated", "CATH (real)"),
    title: str | None = (
        "Backbone cartoons: helix ribbons, strand arrows, coil tubes "
        "(colour runs N-terminus to C-terminus)"
    ),
) -> Path:
    """Two rows of cartoons -- generated above, real below -- as one PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, coords in (("generated", generated), ("reference", reference)):
        if coords is not None and not is_full_backbone(coords):
            raise ValueError(
                f"{name} needs all four backbone atoms; got "
                f"{tuple(coords.shape)}"
            )

    rows = [(row_labels[0], generated)]
    if reference is not None:
        rows.append((row_labels[1], reference))

    # First pass: build every cell, so one shared scale can cover them all.
    cells = []
    for label, coords in rows:
        chosen = coords[_pick(coords, count)]
        ss = assign_secondary_structure(chosen)
        arr = _as_numpy(chosen)
        cells.append([cartoon_polys(arr[i], ss[i]) for i in range(len(arr))])
    span = max(
        float(np.abs(polys).max()) for row in cells for polys, _ in row
    ) * 1.04

    fig, axes = plt.subplots(
        len(rows),
        count,
        figsize=(cell_inches * count, cell_inches * 0.72 * len(rows)),
        squeeze=False,
    )
    fig.patch.set_facecolor("#ffffff")

    for r, ((label, _), row) in enumerate(zip(rows, cells)):
        for c in range(count):
            ax = axes[r][c]
            if c < len(row):
                paint(ax, row[c][0], row[c][1], span)
            else:
                ax.axis("off")
        axes[r][0].axis("on")
        axes[r][0].set_ylabel(label, fontsize=11, color="#191919")
        axes[r][0].set_xticks([])
        axes[r][0].set_yticks([])
        for spine in axes[r][0].spines.values():
            spine.set_visible(False)

    if title:
        fig.suptitle(title, fontsize=12, color="#191919", y=0.99)
    fig.subplots_adjust(
        left=0.03, right=0.997, top=0.90 if title else 0.995,
        bottom=0.005, wspace=0.01, hspace=0.01,
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    return out
