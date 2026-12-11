"""Geometric checks on generated protein backbones.

Enough to answer one question -- does this look like a protein? -- and no
more. Every metric is invariant to rotation and translation, so generated and
real backbones compare directly without alignment.

Input is ``(N, L, 4, 3)``: ``N`` structures of ``L`` residues, each residue
carrying its ``N, CA, C, O`` atoms.
"""

from __future__ import annotations

import numpy as np
import torch

N_IDX, CA_IDX, C_IDX, O_IDX = 0, 1, 2, 3

#: DSSP electrostatic hydrogen-bond model (Kabsch & Sander, 1983).
DSSP_Q1, DSSP_Q2, DSSP_F = 0.42, 0.20, 332.0
DSSP_ENERGY_CUTOFF = -0.5  # kcal/mol


# --------------------------------------------------------------------------- #
# Shape helpers
# --------------------------------------------------------------------------- #
def is_full_backbone(coords: torch.Tensor) -> bool:
    """True when ``coords`` carries all four backbone atoms per residue."""
    return coords.ndim == 4 and coords.shape[-2] >= 4


def ca_trace(coords: torch.Tensor) -> torch.Tensor:
    """The C-alpha coordinates, shape ``(N, L, 3)``, from either input shape."""
    if coords.ndim == 4:
        return coords[:, :, CA_IDX]
    return coords


def _require_full(coords: torch.Tensor, what: str) -> None:
    if not is_full_backbone(coords):
        raise ValueError(
            f"{what} needs all four backbone atoms ('N', 'CA', 'C', 'O'); "
            f"got shape {tuple(coords.shape)}."
        )



def consecutive_distances(coords: torch.Tensor) -> torch.Tensor:
    """Distances between consecutive C-alpha atoms, shape ``(N, L-1)``."""
    ca = ca_trace(coords)
    return (ca[:, 1:] - ca[:, :-1]).norm(dim=-1)


def radius_of_gyration(coords: torch.Tensor) -> torch.Tensor:
    """Radius of gyration over C-alpha atoms, shape ``(N,)``.

    Compare against the measured distribution for real crops of the same
    length (13.9 +/- 2.5 A at L=64 on CATH); scaling laws quoted for whole
    globular proteins do not transfer to fixed-length crops.
    """
    ca = ca_trace(coords)
    centred = ca - ca.mean(dim=1, keepdim=True)
    return centred.pow(2).sum(dim=-1).mean(dim=-1).sqrt()


def clash_fraction(coords: torch.Tensor, threshold: float = 3.5,
                   min_sep: int = 2) -> torch.Tensor:
    """Fraction of C-alpha pairs closer than ``threshold`` A, shape ``(N,)``.

    Only pairs at least ``min_sep`` apart in sequence are counted, since bonded
    neighbours are legitimately 3.8 A apart.
    """
    ca = ca_trace(coords)
    length = ca.shape[1]
    dist = torch.cdist(ca, ca)
    iu = torch.triu_indices(length, length, offset=min_sep, device=ca.device)
    return (dist[:, iu[0], iu[1]] < threshold).float().mean(dim=-1)


# --------------------------------------------------------------------------- #
# Secondary structure: real DSSP hydrogen bonds
# --------------------------------------------------------------------------- #
def dssp_hbonds(coords: torch.Tensor) -> torch.Tensor:
    """DSSP hydrogen-bond map, shape ``(N, L, L)`` of booleans.

    ``hb[n, i, j]`` is True when the **N-H of residue i** donates a hydrogen
    bond to the **C=O of residue j**, under the electrostatic model of Kabsch
    & Sander (1983)::

        E = 0.42 * 0.20 * 332 * (1/r_ON + 1/r_CH - 1/r_OH - 1/r_CN)

    with a bond declared at ``E < -0.5`` kcal/mol. The amide hydrogen is not
    in the file, so it is placed where DSSP places it: on the nitrogen, along
    the direction opposite the preceding residue's carbonyl.

    This is the real definition, not an approximation from the C-alpha trace --
    which is exactly what the four-atom representation buys.
    """
    _require_full(coords, "dssp_hbonds")
    _, length, _, _ = coords.shape
    N = coords[:, :, N_IDX]
    C = coords[:, :, C_IDX]
    O = coords[:, :, O_IDX]

    # Amide H on residue i, from the C=O of residue i-1. Residue 0 has none.
    co = C[:, :-1] - O[:, :-1]
    co = co / co.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    H = torch.zeros_like(N)
    H[:, 1:] = N[:, 1:] + co

    def inv(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 1.0 / torch.cdist(a, b).clamp_min(1e-3)

    # donor i (N, H) -> acceptor j (C, O)
    energy = DSSP_Q1 * DSSP_Q2 * DSSP_F * (
        inv(O, N).transpose(1, 2) + inv(C, H).transpose(1, 2)
        - inv(O, H).transpose(1, 2) - inv(C, N).transpose(1, 2)
    )

    bonded = energy < DSSP_ENERGY_CUTOFF
    # Residue 0 has no amide hydrogen; a residue cannot bond to itself or a
    # direct neighbour.
    bonded[:, 0, :] = False
    idx = torch.arange(length, device=coords.device)
    close = (idx[:, None] - idx[None, :]).abs() < 2
    bonded[:, close] = False
    return bonded


def assign_secondary_structure(coords: torch.Tensor) -> np.ndarray:
    """Per-residue secondary structure, shape ``(N, L)`` of ``H``/``E``/``C``.

    Follows DSSP's pattern rules on the hydrogen-bond map from
    :func:`dssp_hbonds`, with ``hb[i, j]`` meaning "N-H of i bonds to C=O of j":

    *   **H (alpha-helix)** -- two overlapping 4-turns: ``hb[i+4, i]`` and
        ``hb[i+5, i+1]`` mark residues ``i+1 .. i+4``.
    *   **E (beta-strand)** -- residues in a bridge, parallel or antiparallel,
        by DSSP's two bridge patterns.

    """
    _require_full(coords, "assign_secondary_structure")
    n_struct, length, _, _ = coords.shape
    hb = dssp_hbonds(coords).cpu().numpy()
    labels = np.full((n_struct, length), "C", dtype="<U1")
    if length < 6:
        return labels

    helix = np.zeros((n_struct, length), dtype=bool)

    # --- alpha-helix: two overlapping 4-turns -------------------------- #
    rows = np.arange(4, length)
    cols = np.arange(0, length - 4)
    turn4 = hb[:, rows, cols]  # turn4[:, i] == hb[i+4, i]
    starts = turn4[:, :-1] & turn4[:, 1:]  # 4-turn at i and at i+1
    for k in range(1, 5):  # mark residues i+1 .. i+4
        helix[:, k : k + starts.shape[1]] |= starts

    # --- beta bridges, DSSP's two patterns ----------------------------- #
    bt = hb.transpose(0, 2, 1)
    antiparallel = (hb & bt) | (_shift(hb, -1, 1) & _shift(bt, 1, -1))
    parallel = (_shift(hb, 0, -1) & _shift(bt, 0, 1)) | (
        _shift(bt, -1, 0) & _shift(hb, 1, 0)
    )
    idx = np.arange(length)
    far = np.abs(idx[:, None] - idx[None, :]) >= 3
    # DSSP's bridge patterns reference i-1 and i+1, so the chain's first and
    # last residue cannot be bridge partners.
    interior = (idx > 0) & (idx < length - 1)
    pairs = (antiparallel | parallel) & far & interior[:, None] & interior[None, :]
    # A residue is in a strand if it bridges anything, either way round.
    strand = pairs.any(axis=2) | pairs.any(axis=1)

    labels[strand & ~helix] = "E"
    labels[helix] = "H"
    return labels


def _shift(mat: np.ndarray, di: int, dj: int) -> np.ndarray:
    """``out[n, i, j] = mat[n, i + di, j + dj]``, zero-filled outside."""
    out = np.zeros_like(mat)
    _, rows, cols = mat.shape
    si = slice(max(0, -di), rows - max(0, di))
    sj = slice(max(0, -dj), cols - max(0, dj))
    ti = slice(max(0, di), rows - max(0, -di))
    tj = slice(max(0, dj), cols - max(0, -dj))
    out[:, si, sj] = mat[:, ti, tj]
    return out


# --------------------------------------------------------------------------- #


def secondary_structure_content(coords: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-backbone fraction of residues assigned helix / strand / coil."""
    labels = assign_secondary_structure(coords)
    return {
        "helix": (labels == "H").mean(axis=1),
        "strand": (labels == "E").mean(axis=1),
        "coil": (labels == "C").mean(axis=1),
    }


def summarise(coords: torch.Tensor) -> dict[str, float]:
    """The handful of numbers worth logging during a run."""
    coords = coords.detach().float().cpu()
    ss = secondary_structure_content(coords)
    return {
        "ca_ca_mean": float(consecutive_distances(coords).mean()),
        "radius_of_gyration": float(radius_of_gyration(coords).mean()),
        "clash_fraction": float(clash_fraction(coords).mean()),
        "pct_helix": float(ss["helix"].mean() * 100),
        "pct_strand": float(ss["strand"].mean() * 100),
    }
