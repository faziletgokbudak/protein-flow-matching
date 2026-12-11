"""Geometric quality metrics for generated protein backbones.

Every metric here is invariant to rotation and translation, so generated and
real backbones are directly comparable without alignment.

Input shapes
------------
``(N, L, 4, 3)``
    Full backbone: residues of ``N, CA, C, O``. Enables real bond geometry,
    true phi/psi/omega torsions, and DSSP hydrogen-bond secondary structure.
``(N, L, 3)``
    C-alpha trace only. The subset of metrics that need nothing else still
    work; those that need ``N``, ``C`` or ``O`` raise.

What these do and do not show
-----------------------------
These measure whether a backbone is *geometrically* protein-like: correct bond
lengths and torsions, no atoms sharing space, plausible compactness, and real
hydrogen-bonded secondary structure. They do **not** measure designability --
whether a sequence exists that folds to the shape -- which needs an
inverse-folding and structure-prediction round trip (e.g. ProteinMPNN followed
by ESMFold) and is not implemented here.
"""

from __future__ import annotations

import numpy as np
import torch

from .cath import BACKBONE_ATOMS, CA_CA_DISTANCE

N_IDX, CA_IDX, C_IDX, O_IDX = 0, 1, 2, 3

#: Canonical backbone bond lengths in angstrom.
BOND_N_CA = 1.458
BOND_CA_C = 1.525
BOND_C_O = 1.231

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
            f"{what} needs all four backbone atoms {BACKBONE_ATOMS}; "
            f"got shape {tuple(coords.shape)}. Build the dataset with "
            "atoms=('N','CA','C','O')."
        )


def _dihedral(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor,
              p3: torch.Tensor) -> torch.Tensor:
    """Torsion angle p0-p1-p2-p3 in degrees, IUPAC sign convention.

    This is the convention backbone phi/psi/omega are quoted in: an ideal
    alpha-helix sits near (-57, -47) and a trans peptide bond at omega = 180.
    """
    b0, b1, b2 = p1 - p0, p2 - p1, p3 - p2
    n1 = torch.cross(b0, b1, dim=-1)
    n2 = torch.cross(b1, b2, dim=-1)
    b1_hat = b1 / b1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    m = torch.cross(n1, b1_hat, dim=-1)
    # Negated to land on the IUPAC sign convention: verified against real
    # helices, which must give phi/psi near (-57, -47), not (+57, +47).
    return -torch.rad2deg(torch.atan2((m * n2).sum(-1), (n1 * n2).sum(-1)))


# --------------------------------------------------------------------------- #
# Bond geometry
# --------------------------------------------------------------------------- #
def consecutive_distances(coords: torch.Tensor) -> torch.Tensor:
    """Distances between consecutive C-alpha atoms, shape ``(N, L-1)``."""
    ca = ca_trace(coords)
    return (ca[:, 1:] - ca[:, :-1]).norm(dim=-1)


def bond_length_error(coords: torch.Tensor) -> torch.Tensor:
    """Mean absolute deviation of C-alpha spacing from 3.80 A, shape ``(N,)``."""
    return (consecutive_distances(coords) - CA_CA_DISTANCE).abs().mean(dim=-1)


def backbone_bonds(coords: torch.Tensor) -> dict[str, torch.Tensor]:
    """The four covalent backbone bond lengths, each flattened per structure.

    Returns a dict of ``N-CA``, ``CA-C``, ``C=O`` (intra-residue) and ``C-N``
    (the peptide bond joining consecutive residues).
    """
    _require_full(coords, "backbone_bonds")
    return {
        "N-CA": (coords[:, :, CA_IDX] - coords[:, :, N_IDX]).norm(dim=-1),
        "CA-C": (coords[:, :, C_IDX] - coords[:, :, CA_IDX]).norm(dim=-1),
        "C=O": (coords[:, :, O_IDX] - coords[:, :, C_IDX]).norm(dim=-1),
        "C-N": (coords[:, 1:, N_IDX] - coords[:, :-1, C_IDX]).norm(dim=-1),
    }


# --------------------------------------------------------------------------- #
# Torsions
# --------------------------------------------------------------------------- #
def phi_psi_omega(coords: torch.Tensor) -> dict[str, torch.Tensor]:
    """Backbone torsions in degrees.

    ``phi`` is defined for residues 1..L-1, ``psi`` and ``omega`` for 0..L-2,
    so each has length ``L-1``.
    """
    _require_full(coords, "phi_psi_omega")
    n, ca, c = coords[:, :, N_IDX], coords[:, :, CA_IDX], coords[:, :, C_IDX]
    return {
        "phi": _dihedral(c[:, :-1], n[:, 1:], ca[:, 1:], c[:, 1:]),
        "psi": _dihedral(n[:, :-1], ca[:, :-1], c[:, :-1], n[:, 1:]),
        "omega": _dihedral(ca[:, :-1], c[:, :-1], n[:, 1:], ca[:, 1:]),
    }


def trans_fraction(coords: torch.Tensor) -> torch.Tensor:
    """Fraction of peptide bonds in the trans conformation, shape ``(N,)``.

    Real proteins are >99% trans; cis bonds are rare and mostly pre-proline.
    """
    omega = phi_psi_omega(coords)["omega"]
    return (omega.abs() > 90.0).float().mean(dim=-1)


# --------------------------------------------------------------------------- #
# C-alpha pseudo-torsions (work without N/C/O)
# --------------------------------------------------------------------------- #
def pseudo_bond_angles(coords: torch.Tensor) -> torch.Tensor:
    """Angle tau over C-alpha triples (i, i+1, i+2), in degrees, ``(N, L-2)``."""
    ca = ca_trace(coords)
    v1 = ca[:, :-2] - ca[:, 1:-1]
    v2 = ca[:, 2:] - ca[:, 1:-1]
    cos = (v1 * v2).sum(-1) / (v1.norm(dim=-1) * v2.norm(dim=-1)).clamp_min(1e-8)
    return torch.rad2deg(cos.clamp(-1.0, 1.0).arccos())


def pseudo_dihedrals(coords: torch.Tensor) -> torch.Tensor:
    """C-alpha pseudo-dihedral alpha over (i..i+3), degrees, ``(N, L-3)``.

    The sign follows P-SEA and the C-alpha-trace literature, in which a
    right-handed alpha-helix is **positive** (~+50 deg) -- the opposite sign to
    the IUPAC torsion used for phi/psi. Verified in ``tests/test_metrics.py``.
    """
    ca = ca_trace(coords)
    return _dihedral(ca[:, :-3], ca[:, 1:-2], ca[:, 2:-1], ca[:, 3:])


# --------------------------------------------------------------------------- #
# Packing
# --------------------------------------------------------------------------- #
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


def backbone_clash_fraction(coords: torch.Tensor, threshold: float = 2.0,
                            min_sep: int = 2) -> torch.Tensor:
    """Fraction of all backbone atom pairs closer than ``threshold`` A.

    Atoms within ``min_sep`` residues of each other are excluded, since nearby
    residues are covalently close by construction.
    """
    _require_full(coords, "backbone_clash_fraction")
    n, length, atoms, _ = coords.shape
    flat = coords.reshape(n, length * atoms, 3)
    dist = torch.cdist(flat, flat)

    res_id = torch.arange(length, device=coords.device).repeat_interleave(atoms)
    far = (res_id[:, None] - res_id[None, :]).abs() >= min_sep
    mask = torch.triu(far, diagonal=1)
    return (dist[:, mask] < threshold).float().mean(dim=-1)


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
    n_struct, length, _, _ = coords.shape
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

    Falls back to the C-alpha-only P-SEA distance criteria when the input is a
    bare C-alpha trace; see :func:`assign_secondary_structure_psea`.
    """
    if not is_full_backbone(coords):
        return assign_secondary_structure_psea(coords)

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
    n, rows, cols = mat.shape
    si = slice(max(0, -di), rows - max(0, di))
    sj = slice(max(0, -dj), cols - max(0, dj))
    ti = slice(max(0, di), rows - max(0, -di))
    tj = slice(max(0, dj), cols - max(0, -dj))
    out[:, si, sj] = mat[:, ti, tj]
    return out


# --------------------------------------------------------------------------- #
# Secondary structure: C-alpha-only fallback (P-SEA)
# --------------------------------------------------------------------------- #
HELIX_MIN_WINDOWS = 3
STRAND_MIN_WINDOWS = 2


def _in_range(value: torch.Tensor, centre: float, tol: float) -> torch.Tensor:
    return (value - centre).abs() <= tol


def assign_secondary_structure_psea(
    coords: torch.Tensor,
    helix_min_windows: int = HELIX_MIN_WINDOWS,
    strand_min_windows: int = STRAND_MIN_WINDOWS,
) -> np.ndarray:
    """P-SEA distance criteria on a C-alpha trace, shape ``(N, L)``.

    Used only when ``N``, ``C`` and ``O`` are unavailable, since DSSP cannot be
    computed from C-alpha positions alone. Runs of flagged windows shorter than
    the minimum are dropped **in window space**: an isolated spurious window is
    already five residues long, so a residue-space length filter would let it
    through unchallenged.
    """
    ca = ca_trace(coords)
    n_struct, length, _ = ca.shape
    labels = np.full((n_struct, length), "C", dtype="<U1")
    if length < 5:
        return labels

    dist = torch.cdist(ca, ca)

    def offset(k: int) -> torch.Tensor:
        idx = torch.arange(length - k, device=ca.device)
        return dist[:, idx, idx + k]

    width = length - 4
    d2, d3, d4 = offset(2)[:, :width], offset(3)[:, :width], offset(4)

    h_win = _in_range(d2, 5.5, 0.5) & _in_range(d3, 5.3, 0.5) & _in_range(d4, 6.4, 0.6)
    e_win = _in_range(d2, 6.7, 0.6) & _in_range(d3, 9.9, 0.9) & _in_range(d4, 12.4, 1.1)

    h_win = _drop_short_runs(h_win.cpu().numpy(), helix_min_windows)
    e_win = _drop_short_runs(e_win.cpu().numpy(), strand_min_windows)

    helix = np.zeros((n_struct, length), dtype=bool)
    strand = np.zeros((n_struct, length), dtype=bool)
    for k in range(5):
        helix[:, k : k + width] |= h_win
        strand[:, k : k + width] |= e_win

    labels[strand & ~helix] = "E"
    labels[helix] = "H"
    return labels


def _drop_short_runs(mask: np.ndarray, min_run: int) -> np.ndarray:
    """Zero out runs of ``True`` shorter than ``min_run`` along the last axis."""
    if min_run <= 1:
        return mask.copy()
    padded = np.pad(mask, ((0, 0), (1, 1)), constant_values=False).astype(np.int8)
    diff = np.diff(padded, axis=1)
    out = np.zeros_like(mask)
    for i in range(mask.shape[0]):
        starts = np.flatnonzero(diff[i] == 1)
        ends = np.flatnonzero(diff[i] == -1)
        for s, e in zip(starts, ends):
            if e - s >= min_run:
                out[i, s:e] = True
    return out


def secondary_structure_content(coords: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-backbone fraction of residues assigned helix / strand / coil."""
    labels = assign_secondary_structure(coords)
    return {
        "helix": (labels == "H").mean(axis=1),
        "strand": (labels == "E").mean(axis=1),
        "coil": (labels == "C").mean(axis=1),
    }


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def summarise(coords: torch.Tensor) -> dict[str, float]:
    """Compute every applicable metric and reduce each to a scalar."""
    coords = coords.detach().float().cpu()
    bond = consecutive_distances(coords)
    ss = secondary_structure_content(coords)

    out = {
        "ca_ca_mean": float(bond.mean()),
        "ca_ca_std": float(bond.std()),
        "radius_of_gyration": float(radius_of_gyration(coords).mean()),
        "clash_fraction": float(clash_fraction(coords).mean()),
        "pct_helix": float(ss["helix"].mean() * 100),
        "pct_strand": float(ss["strand"].mean() * 100),
        "pct_coil": float(ss["coil"].mean() * 100),
    }
    if is_full_backbone(coords):
        bonds = backbone_bonds(coords)
        out.update(
            {
                "bond_N_CA": float(bonds["N-CA"].mean()),
                "bond_CA_C": float(bonds["CA-C"].mean()),
                "bond_C_O": float(bonds["C=O"].mean()),
                "bond_C_N": float(bonds["C-N"].mean()),
                "pct_trans_omega": float(trans_fraction(coords).mean() * 100),
                "backbone_clash_fraction": float(backbone_clash_fraction(coords).mean()),
            }
        )
    return out


def comparison_table(generated: torch.Tensor, reference: torch.Tensor) -> str:
    """Format a side-by-side metric table of generated vs real backbones."""
    gen, ref = summarise(generated), summarise(reference)
    width = max(len(k) for k in gen) + 2
    lines = [
        f"{'metric':<{width}}{'generated':>12}{'CATH (real)':>14}",
        "-" * (width + 26),
    ]
    for key in gen:
        lines.append(f"{key:<{width}}{gen[key]:>12.3f}{ref[key]:>14.3f}")
    return "\n".join(lines)
