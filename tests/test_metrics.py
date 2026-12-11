"""Checks on the geometric metrics, against known answers.

Reference structures are built from ideal internal coordinates (Engh & Huber
bond lengths, textbook torsions), so what each metric is compared against is
independently known rather than recorded from an earlier run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from protein_flow import metrics as M

ALPHA = (-57.0, -47.0)
BETA = (-120.0, 130.0)


# --------------------------------------------------------------------------- #
# Reference geometry
# --------------------------------------------------------------------------- #
def ideal_helix(n: int = 24, radius: float = 2.3, rise: float = 1.5,
                turn_deg: float = 100.0) -> torch.Tensor:
    """An ideal **right-handed** alpha-helix C-alpha trace, shape ``(n, 3)``.

    These are the textbook parameters: 3.6 residues per turn (100 deg each),
    1.5 A rise per residue, 2.3 A C-alpha radius.
    """
    t = math.radians(turn_deg) * np.arange(n)
    xyz = np.stack([radius * np.cos(t), radius * np.sin(t), rise * np.arange(n)], -1)
    return torch.tensor(xyz, dtype=torch.float32)


def ideal_strand(n: int = 24, rise: float = 3.3, zig: float = 0.95) -> torch.Tensor:
    """An ideal extended beta-strand C-alpha trace, shape ``(n, 3)``."""
    i = np.arange(n)
    xyz = np.stack([zig * (-1.0) ** i, np.zeros(n), rise * i], -1)
    return torch.tensor(xyz, dtype=torch.float32)


def random_rotation(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(3, 3, generator=g)
    q, r = torch.linalg.qr(a)
    return q * torch.sign(torch.diagonal(r))
# --------------------------------------------------------------------------- #
#: Ideal backbone geometry (Engh & Huber).
_B_N_CA, _B_CA_C, _B_C_N, _B_C_O = 1.458, 1.525, 1.329, 1.231
_A_N_CA_C, _A_CA_C_N, _A_C_N_CA, _A_CA_C_O = 111.2, 116.2, 121.7, 120.8


def _place(a: np.ndarray, b: np.ndarray, c: np.ndarray,
           bond: float, angle_deg: float, torsion_deg: float) -> np.ndarray:
    """Place atom D given A-B-C and the internal coordinates of D (NeRF)."""
    angle, torsion = math.radians(angle_deg), math.radians(torsion_deg)
    bc = c - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    local = np.array([
        -bond * math.cos(angle),
        bond * math.sin(angle) * math.cos(torsion),
        bond * math.sin(angle) * math.sin(torsion),
    ])
    basis = np.array([bc, np.cross(n, bc), n])
    return c + local @ basis


def build_backbone(n_res: int, phi: float, psi: float, omega: float = 180.0) -> torch.Tensor:
    """Build an ideal ``(L, 4, 3)`` backbone with the given constant torsions.

    Constructing from torsions and then measuring them back is a round-trip
    test: it pins the sign convention of :func:`phi_psi_omega` to the textbook
    values rather than to whatever the code currently produces.
    """
    N = np.array([0.0, 0.0, 0.0])
    CA = np.array([_B_N_CA, 0.0, 0.0])
    C = _place(np.array([0.0, 1.0, 0.0]), N, CA, _B_CA_C, _A_N_CA_C, 0.0)
    res = [[N, CA, C]]
    for _ in range(1, n_res):
        pN, pCA, pC = res[-1]
        nN = _place(pN, pCA, pC, _B_C_N, _A_CA_C_N, psi)
        nCA = _place(pCA, pC, nN, _B_N_CA, _A_C_N_CA, omega)
        nC = _place(pC, nN, nCA, _B_CA_C, _A_N_CA_C, phi)
        res.append([nN, nCA, nC])

    out = []
    for n_, ca_, c_ in res:
        o_ = _place(n_, ca_, c_, _B_C_O, _A_CA_C_O, psi + 180.0)
        out.append([n_, ca_, c_, o_])
    return torch.tensor(np.array(out), dtype=torch.float32)


# --------------------------------------------------------------------------- #
# The builder itself
# --------------------------------------------------------------------------- #
def test_builder_reproduces_canonical_bond_lengths():
    bb = build_backbone(12, *ALPHA)
    n, ca, c, o = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
    assert (ca - n).norm(dim=-1).mean() == pytest.approx(_B_N_CA, abs=1e-3)
    assert (c - ca).norm(dim=-1).mean() == pytest.approx(_B_CA_C, abs=1e-3)
    assert (o - c).norm(dim=-1).mean() == pytest.approx(_B_C_O, abs=1e-3)
    assert (n[1:] - c[:-1]).norm(dim=-1).mean() == pytest.approx(_B_C_N, abs=1e-3)


def test_ideal_helix_has_38_angstrom_ca_spacing():
    d = M.consecutive_distances(build_backbone(16, *ALPHA)[None])
    assert d.mean().item() == pytest.approx(3.80, abs=0.03)


# --------------------------------------------------------------------------- #
# Shape metrics
# --------------------------------------------------------------------------- #
def test_consecutive_distances_shape_and_value():
    coords = torch.zeros(2, 4, 3)
    coords[:, :, 0] = torch.arange(4, dtype=torch.float32) * 3.8
    d = M.consecutive_distances(coords)
    assert d.shape == (2, 3)
    assert torch.allclose(d, torch.full((2, 3), 3.8))


def test_ca_trace_extracts_the_alpha_carbon():
    bb = build_backbone(6, *ALPHA)[None]
    assert torch.equal(M.ca_trace(bb), bb[:, :, M.CA_IDX])
    trace = torch.randn(2, 6, 3)
    assert torch.equal(M.ca_trace(trace), trace)


def test_clash_fraction_flags_overlapping_atoms():
    spread = ideal_strand(12)[None]
    assert M.clash_fraction(spread).item() == pytest.approx(0.0)
    collapsed = torch.zeros(1, 12, 3)
    assert M.clash_fraction(collapsed).item() == pytest.approx(1.0)


def test_radius_of_gyration_grows_with_extension():
    compact = ideal_helix(24)[None]
    extended = ideal_strand(24)[None]
    assert M.radius_of_gyration(extended) > M.radius_of_gyration(compact)


@pytest.mark.parametrize(
    "fn", [M.consecutive_distances, M.radius_of_gyration, M.clash_fraction]
)
def test_metrics_are_invariant_to_rotation_and_translation(fn):
    coords = ideal_helix(20)[None]
    moved = coords @ random_rotation(1).T + torch.tensor([10.0, -3.0, 7.0])
    assert torch.allclose(fn(coords), fn(moved), atol=1e-4)


# --------------------------------------------------------------------------- #
# Secondary structure (DSSP)
# --------------------------------------------------------------------------- #
def test_dssp_finds_the_helix():
    labels = M.assign_secondary_structure(build_backbone(20, *ALPHA)[None])[0]
    assert (labels == "H").mean() > 0.7
    assert (labels == "E").sum() == 0


def test_dssp_finds_no_helix_in_a_strand():
    labels = M.assign_secondary_structure(build_backbone(20, *BETA)[None])[0]
    assert (labels == "H").sum() == 0


def test_secondary_structure_content_sums_to_one():
    batch = torch.stack([build_backbone(18, *ALPHA), build_backbone(18, *BETA)])
    ss = M.secondary_structure_content(batch)
    total = ss["helix"] + ss["strand"] + ss["coil"]
    assert np.allclose(total, 1.0)


def test_secondary_structure_needs_the_full_backbone():
    with pytest.raises(ValueError, match="four backbone atoms"):
        M.assign_secondary_structure(ideal_helix(20)[None])


def test_summarise_reports_the_expected_keys():
    batch = build_backbone(20, *ALPHA)[None]
    out = M.summarise(batch)
    assert set(out) == {
        "ca_ca_mean",
        "radius_of_gyration",
        "clash_fraction",
        "pct_helix",
        "pct_strand",
    }
    assert out["ca_ca_mean"] == pytest.approx(3.80, abs=0.05)
    assert out["pct_helix"] > 70.0
