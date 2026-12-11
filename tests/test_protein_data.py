"""Protein crop sampling, augmentation and the protein normalisation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from protein_flow.cath import CA_CA_DISTANCE, Domain, parse_ca_trace
from protein_flow.metrics import consecutive_distances
from protein_flow.protein_data import ProteinBackboneDataset, random_rotations


def synthetic_segments(count: int = 12, length: int = 80) -> list[np.ndarray]:
    """Backbone-like segments with correct 3.8 A spacing and random direction."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(count):
        steps = rng.normal(size=(length - 1, 3))
        steps /= np.linalg.norm(steps, axis=1, keepdims=True)
        coords = np.concatenate([[[0.0, 0.0, 0.0]], np.cumsum(steps * CA_CA_DISTANCE, 0)])
        out.append(coords.astype(np.float32))
    return out


# --------------------------------------------------------------------------- #
# Rotations
# --------------------------------------------------------------------------- #
def test_random_rotations_are_proper_rotations():
    r = random_rotations(64, generator=torch.Generator().manual_seed(0))
    assert r.shape == (64, 3, 3)
    eye = torch.eye(3).expand_as(r)
    assert torch.allclose(torch.bmm(r, r.transpose(1, 2)), eye, atol=1e-5)
    # Proper rotations, not reflections.
    assert torch.allclose(torch.linalg.det(r), torch.ones(64), atol=1e-5)


def test_random_rotations_cover_the_sphere():
    """Rotated unit vectors should have a mean near zero, not a preferred axis."""
    r = random_rotations(4000, generator=torch.Generator().manual_seed(1))
    pts = r @ torch.tensor([1.0, 0.0, 0.0])
    assert pts.mean(dim=0).norm() < 0.08


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def test_batch_shape_centred_and_scaled():
    ds = ProteinBackboneDataset(synthetic_segments(), num_residues=32, holdout_fraction=0.0)
    batch = ds.sample_batch(16)
    assert batch.shape == (16, 32, 3)
    assert torch.allclose(batch.mean(dim=1), torch.zeros(16, 3), atol=1e-5)


def test_rotation_augmentation_preserves_bond_lengths():
    """Augmentation must be a rigid motion: the 3.8 A spacing cannot move."""
    ds = ProteinBackboneDataset(synthetic_segments(), num_residues=32, holdout_fraction=0.0)
    batch = ds.sample_batch(32) * ds.scale  # back to angstrom
    bonds = consecutive_distances(batch)
    assert float(bonds.mean()) == pytest.approx(CA_CA_DISTANCE, abs=1e-3)
    assert float(bonds.std()) < 1e-3


def test_norm_stats_are_isotropic_and_zero_mean():
    """Proteins need one global scale, not per-axis statistics.

    A per-axis standard deviation would scale x, y and z differently, which is
    not a rigid motion and would destroy the fixed C-alpha bond length.
    """
    ds = ProteinBackboneDataset(synthetic_segments(), num_residues=32, holdout_fraction=0.0)
    stats = ds.norm_stats
    assert torch.allclose(stats.mean, torch.zeros(1, 1, 3))
    assert float(stats.std.min()) == pytest.approx(float(stats.std.max()))
    assert float(stats.std[0, 0, 0]) == pytest.approx(ds.scale)


def test_denormalise_round_trip():
    ds = ProteinBackboneDataset(synthetic_segments(), num_residues=32, holdout_fraction=0.0)
    batch = ds.sample_batch(8)
    stats = ds.norm_stats
    assert torch.allclose(stats.normalize(stats.denormalize(batch)), batch, atol=1e-5)


def test_holdout_segments_are_not_in_training():
    ds = ProteinBackboneDataset(
        synthetic_segments(count=20), num_residues=32, holdout_fraction=0.25
    )
    assert len(ds._holdout_idx) > 0
    assert set(ds._train_idx).isdisjoint(set(ds._holdout_idx))
    assert len(ds.segments) == len(ds._train_idx)


def test_reference_crops_are_real_backbones_in_angstrom():
    ds = ProteinBackboneDataset(
        synthetic_segments(count=20), num_residues=32, holdout_fraction=0.25
    )
    crops = ds.reference_crops(8, holdout=True)
    assert crops.shape == (8, 32, 3)
    assert torch.allclose(crops.mean(dim=1), torch.zeros(8, 3), atol=1e-4)
    assert float(consecutive_distances(crops).mean()) == pytest.approx(
        CA_CA_DISTANCE, abs=1e-3
    )


def test_too_short_segments_are_rejected():
    with pytest.raises(ValueError):
        ProteinBackboneDataset(synthetic_segments(length=10), num_residues=64)


# --------------------------------------------------------------------------- #
# PDB parsing
# --------------------------------------------------------------------------- #
PDB_SAMPLE = [
    "ATOM      1  N   MET A   1      17.928  14.296 -17.556  1.00 19.36",
    "ATOM      2  CA  MET A   1      19.062  13.476 -17.887  1.00 19.64",
    "ATOM      3  C   MET A   1      18.578  12.048 -18.112  1.00 20.14",
    "ATOM      4  CA BMET A   1      99.000  99.000  99.000  0.50 19.64",  # altloc B
    "ATOM      5  CA  GLU A   2      22.062  13.476 -17.887  1.00 19.64",  # 3.0 A
    "ATOM      6  CA  LYS A   7      40.000  13.476 -17.887  1.00 19.64",  # jump
    "HETATM    7  CA  CA  A 101      50.000  50.000  50.000  1.00 19.64",  # not ATOM
]


def test_parse_ca_trace_takes_one_ca_per_residue():
    coords, _ = parse_ca_trace(PDB_SAMPLE)
    assert coords.shape == (3, 3)  # three CA atoms, altloc B and HETATM excluded
    assert coords[0].tolist() == pytest.approx([19.062, 13.476, -17.887])


def test_parse_ca_trace_detects_chain_break():
    _, breaks = parse_ca_trace(PDB_SAMPLE)
    # Residues 2 -> 7 skip numbering and are far apart: a break at index 1.
    assert 1 in breaks


def test_domain_segments_split_on_breaks():
    coords = np.zeros((20, 3), dtype=np.float32)
    coords[:, 0] = np.arange(20) * CA_CA_DISTANCE
    domain = Domain(name="test", coords=coords, breaks=(9,))
    segments = domain.segments(min_length=5)
    assert [len(s) for s in segments] == [10, 10]
    assert domain.segments(min_length=11) == []
