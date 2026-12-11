"""Backbone geometry metrics, checked against structures whose answer is known.

The two tests that matter most here are the sign of the pseudo-dihedral and the
secondary-structure rates: both were wrong in the first version of this module
and both are only catchable by comparing against geometry with a known answer,
not by inspection.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from protein_flow import metrics as M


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
# Bond geometry
# --------------------------------------------------------------------------- #
def test_consecutive_distances_shape_and_value():
    coords = ideal_helix()[None]
    d = M.consecutive_distances(coords)
    assert d.shape == (1, coords.shape[1] - 1)
    # The textbook helix parameters give very nearly the canonical 3.8 A.
    assert d.mean() == pytest.approx(3.8, abs=0.1)


def test_bond_length_error_is_zero_for_canonical_spacing():
    # Points spaced exactly 3.80 A apart along a line.
    coords = torch.zeros(1, 10, 3)
    coords[0, :, 0] = torch.arange(10, dtype=torch.float32) * M.CA_CA_DISTANCE
    assert float(M.bond_length_error(coords)) == pytest.approx(0.0, abs=1e-4)


# --------------------------------------------------------------------------- #
# The dihedral sign -- the bug this file exists to prevent
# --------------------------------------------------------------------------- #
def test_right_handed_helix_has_positive_pseudo_dihedral():
    """A right-handed alpha-helix must give alpha ~ +50 deg, not -50.

    The widely copied "praxeolitic" torsion snippet returns the opposite sign,
    which is correct for backbone phi/psi but wrong for this C-alpha virtual
    torsion as P-SEA and the C-alpha-trace literature define it. Getting it
    backwards silently mirrors every structure the metric reports on.
    """
    alpha = M.pseudo_dihedrals(ideal_helix()[None])
    assert float(alpha.mean()) == pytest.approx(50.0, abs=8.0)
    assert float(alpha.mean()) > 0


def test_helix_and_strand_hit_literature_angles():
    tau_h = float(M.pseudo_bond_angles(ideal_helix()[None]).mean())
    tau_e = float(M.pseudo_bond_angles(ideal_strand()[None]).mean())
    assert tau_h == pytest.approx(89.0, abs=12.0)  # P-SEA: 89 +/- 12
    assert tau_e == pytest.approx(124.0, abs=14.0)  # P-SEA: 124 +/- 14

    alpha_e = M.pseudo_dihedrals(ideal_strand()[None]).abs().mean()
    assert float(alpha_e) == pytest.approx(180.0, abs=25.0)


# --------------------------------------------------------------------------- #
# Invariance
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "fn",
    [
        lambda c: M.consecutive_distances(c),
        lambda c: M.radius_of_gyration(c),
        lambda c: M.pseudo_bond_angles(c),
        lambda c: M.pseudo_dihedrals(c),
        lambda c: M.clash_fraction(c),
    ],
)
def test_metrics_are_invariant_to_rotation_and_translation(fn):
    coords = ideal_helix()[None]
    moved = coords @ random_rotation(1).T + torch.tensor([13.0, -4.0, 7.5])
    assert torch.allclose(fn(coords), fn(moved), atol=1e-3)


# --------------------------------------------------------------------------- #
# Packing
# --------------------------------------------------------------------------- #
def test_clash_fraction_flags_overlapping_atoms():
    # All residues piled on the origin: every non-adjacent pair clashes.
    piled = torch.zeros(1, 8, 3)
    assert float(M.clash_fraction(piled)) == pytest.approx(1.0)
    # An extended strand has none.
    assert float(M.clash_fraction(ideal_strand()[None])) == pytest.approx(0.0)


def test_radius_of_gyration_grows_with_extension():
    assert float(M.radius_of_gyration(ideal_strand()[None])) > float(
        M.radius_of_gyration(ideal_helix()[None])
    )


# --------------------------------------------------------------------------- #
# Secondary structure
# --------------------------------------------------------------------------- #
def test_ideal_helix_is_assigned_helix():
    labels = M.assign_secondary_structure(ideal_helix(n=24)[None])
    assert (labels[0] == "H").mean() > 0.8


def test_ideal_strand_is_assigned_strand():
    labels = M.assign_secondary_structure(ideal_strand(n=24)[None])
    assert (labels[0] == "E").mean() > 0.8


def random_walk_backbones(n: int = 200, length: int = 48, seed: int = 0) -> torch.Tensor:
    """Unstructured chains with *correct* 3.8 A spacing, shape ``(n, L, 3)``.

    Realistic local geometry is the point: these occasionally satisfy a P-SEA
    window by chance, which pure Gaussian noise never does.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        steps = rng.normal(size=(length - 1, 3))
        steps /= np.linalg.norm(steps, axis=1, keepdims=True)
        out.append(
            np.concatenate([[[0.0, 0.0, 0.0]], np.cumsum(steps * M.CA_CA_DISTANCE, 0)])
        )
    return torch.tensor(np.stack(out), dtype=torch.float32)


def test_unstructured_chains_are_mostly_coil():
    """Random walks with correct bond lengths must come back nearly all coil.

    This is the regression test for the run-length filter being applied in the
    wrong space. The original code expanded every flagged 5-residue window to
    residues *first* and filtered short runs afterwards -- but an isolated
    spurious window is already 5 residues long, so it sailed through a
    5-residue minimum unchallenged. Filtering in window space instead demands
    several *overlapping* windows agree, which chance hits do not.

    Measured on this data: filtering in window space leaves 1.6% of residues
    structured; filtering after expansion leaves 12.0%. Pure Gaussian noise
    does not separate the two -- its bond lengths are so wrong that no window
    is ever flagged either way -- which is why this test builds proper chains.
    """
    labels = M.assign_secondary_structure(random_walk_backbones())
    structured = float((labels != "C").mean())
    assert structured < 0.05, f"{structured:.1%} of unstructured residues called structure"


def test_pure_noise_is_all_coil():
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(32, 40, 3, generator=g) * 8.0
    labels = M.assign_secondary_structure(noise)
    assert (labels == "C").mean() > 0.99


def test_drop_short_runs():
    mask = np.array([[True, True, False, True, True, True, True, False]])
    kept = M._drop_short_runs(mask, 4)
    assert kept.tolist() == [[False, False, False, True, True, True, True, False]]
    assert M._drop_short_runs(mask, 1).tolist() == mask.tolist()


def test_secondary_structure_content_sums_to_one():
    coords = torch.cat([ideal_helix()[None], ideal_strand()[None]])
    ss = M.secondary_structure_content(coords)
    total = ss["helix"] + ss["strand"] + ss["coil"]
    assert np.allclose(total, 1.0)


# --------------------------------------------------------------------------- #
# Summary helpers
# --------------------------------------------------------------------------- #
def test_summarise_and_comparison_table():
    coords = ideal_helix()[None]
    summary = M.summarise(coords)
    assert set(summary) >= {"ca_ca_mean", "clash_fraction", "pct_helix"}
    table = M.comparison_table(coords, ideal_strand()[None])
    assert "generated" in table and "CATH (real)" in table


# --------------------------------------------------------------------------- #
# Full N/CA/C/O backbones, built from known internal coordinates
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
    for i, (n_, ca_, c_) in enumerate(res):
        nxt = res[i + 1][0] if i + 1 < len(res) else None
        o_ = (
            _place(n_, ca_, c_, _B_C_O, _A_CA_C_O, psi + 180.0)
            if nxt is None
            else _place(n_, ca_, c_, _B_C_O, _A_CA_C_O, psi + 180.0)
        )
        out.append([n_, ca_, c_, o_])
    return torch.tensor(np.array(out), dtype=torch.float32)


def test_builder_reproduces_canonical_bond_lengths():
    bb = build_backbone(20, *RAMA_ALPHA)[None]
    bonds = M.backbone_bonds(bb)
    assert float(bonds["N-CA"].mean()) == pytest.approx(_B_N_CA, abs=1e-3)
    assert float(bonds["CA-C"].mean()) == pytest.approx(_B_CA_C, abs=1e-3)
    assert float(bonds["C=O"].mean()) == pytest.approx(_B_C_O, abs=1e-3)
    assert float(bonds["C-N"].mean()) == pytest.approx(_B_C_N, abs=1e-3)


RAMA_ALPHA = (-57.0, -47.0)
RAMA_BETA = (-120.0, 130.0)


def test_phi_psi_round_trip_alpha_helix():
    """Torsions measured back must equal the ones built in, with sign.

    An alpha-helix is (-57, -47). The opposite sign convention would return
    (+57, +47) and silently mirror every structure the metric describes.
    """
    bb = build_backbone(24, *RAMA_ALPHA)[None]
    t = M.phi_psi_omega(bb)
    assert float(t["phi"].mean()) == pytest.approx(RAMA_ALPHA[0], abs=1.0)
    assert float(t["psi"].mean()) == pytest.approx(RAMA_ALPHA[1], abs=1.0)
    assert float(t["omega"].abs().mean()) == pytest.approx(180.0, abs=1.0)


def test_phi_psi_round_trip_beta_strand():
    bb = build_backbone(24, *RAMA_BETA)[None]
    t = M.phi_psi_omega(bb)
    assert float(t["phi"].mean()) == pytest.approx(RAMA_BETA[0], abs=1.0)
    assert float(t["psi"].mean()) == pytest.approx(RAMA_BETA[1], abs=1.0)


def test_ideal_helix_has_38_angstrom_ca_spacing():
    bb = build_backbone(24, *RAMA_ALPHA)[None]
    assert float(M.consecutive_distances(bb).mean()) == pytest.approx(3.8, abs=0.1)


def test_dssp_finds_the_helix():
    """Real DSSP hydrogen bonds, not a C-alpha approximation."""
    bb = build_backbone(24, *RAMA_ALPHA)[None]
    labels = M.assign_secondary_structure(bb)
    assert (labels[0] == "H").mean() > 0.7

    hb = M.dssp_hbonds(bb)[0]
    # An alpha-helix is held together by i -> i-4 bonds: N-H of i to C=O of i-4.
    i = torch.arange(4, 24)
    assert bool(hb[i, i - 4].float().mean() > 0.7)


def test_dssp_finds_no_helix_in_a_strand():
    bb = build_backbone(24, *RAMA_BETA)[None]
    labels = M.assign_secondary_structure(bb)
    assert (labels[0] == "H").mean() == 0.0


def test_trans_fraction_detects_cis_bonds():
    assert float(M.trans_fraction(build_backbone(12, *RAMA_ALPHA)[None])) == 1.0
    cis = build_backbone(12, *RAMA_ALPHA, omega=0.0)[None]
    assert float(M.trans_fraction(cis)) == 0.0


def test_ca_trace_extracts_the_alpha_carbon():
    bb = build_backbone(10, *RAMA_ALPHA)[None]
    assert torch.allclose(M.ca_trace(bb), bb[:, :, 1])
    assert M.is_full_backbone(bb)
    assert not M.is_full_backbone(M.ca_trace(bb))


def test_full_backbone_metrics_reject_a_ca_trace():
    ca = M.ca_trace(build_backbone(10, *RAMA_ALPHA)[None])
    for fn in (M.backbone_bonds, M.phi_psi_omega, M.dssp_hbonds):
        with pytest.raises(ValueError, match="four backbone atoms"):
            fn(ca)


def test_backbone_metrics_invariant_to_rigid_motion():
    bb = build_backbone(16, *RAMA_ALPHA)[None]
    moved = bb.reshape(1, -1, 3) @ random_rotation(3).T + torch.tensor([5.0, -2.0, 9.0])
    moved = moved.reshape(bb.shape)
    t1, t2 = M.phi_psi_omega(bb), M.phi_psi_omega(moved)
    for key in t1:
        # Compare on the circle: omega sits at exactly +/-180, where atan2
        # flips branch between two spellings of the same angle.
        delta = (t1[key] - t2[key] + 180.0) % 360.0 - 180.0
        assert float(delta.abs().max()) < 0.05, key
    assert np.array_equal(
        M.assign_secondary_structure(bb), M.assign_secondary_structure(moved)
    )
