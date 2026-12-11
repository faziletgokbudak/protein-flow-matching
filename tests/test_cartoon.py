"""Checks on the cartoon renderer's geometry.

The figure itself can only be judged by eye, but the geometry it is built from
has known answers: a spline runs through its control points, the ribbon frame
is perpendicular to the chain and does not flip, a helix stays helical, and a
strand ends in an arrowhead wider than its body.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from protein_flow import cartoon as C
from protein_flow.metrics import assign_secondary_structure

from test_metrics import build_backbone

ALPHA = (-57.0, -47.0)
BETA = (-120.0, 130.0)


def test_catmull_rom_passes_through_its_control_points():
    pts = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, -1.0], [4.0, 0.5]])
    curve = C.catmull_rom(pts, per_segment=7)
    assert len(curve) == (len(pts) - 1) * 7 + 1
    for i, p in enumerate(pts):
        assert np.allclose(curve[i * 7], p, atol=1e-9)


def test_spectrum_runs_blue_to_red():
    cols = C.spectrum_colors(5)
    assert np.allclose(cols[0], (0.0, 0.0, 1.0))
    assert np.allclose(cols[-1], (1.0, 0.0, 0.0))
    assert np.allclose(cols[2], (0.0, 1.0, 0.0))


def test_ribbon_frame_is_perpendicular_and_unflipped():
    helix = build_backbone(20, *ALPHA).numpy()
    ca, side = C.ribbon_frames(helix)

    assert np.allclose(np.linalg.norm(side, axis=1), 1.0, atol=1e-6)
    tangent = C._unit(np.gradient(ca, axis=0))
    assert np.abs((side * tangent).sum(-1)).max() < 1e-6

    # Consecutive side vectors must not oppose each other; if they did, the
    # ribbon would corkscrew half a turn at every residue.
    dots = (side[1:] * side[:-1]).sum(-1)
    assert dots.min() > 0.0


def test_carbonyl_flip_is_what_keeps_the_frame_smooth():
    """Without the sign fix, a strand's frame alternates nearly 180 degrees."""
    strand = build_backbone(16, *BETA).numpy()
    ca = strand[:, C.CA_IDX]
    tangent = C._unit(np.gradient(ca, axis=0))
    raw = strand[:, C.O_IDX] - strand[:, C.C_IDX]
    raw = C._unit(raw - (raw * tangent).sum(-1, keepdims=True) * tangent)
    unfixed = (raw[1:] * raw[:-1]).sum(-1)

    _, fixed_side = C.ribbon_frames(strand)
    fixed = (fixed_side[1:] * fixed_side[:-1]).sum(-1)

    assert unfixed.min() < -0.8
    assert fixed.min() > 0.8


def test_sweep_is_finite_and_hugs_the_chain():
    helix = build_backbone(18, *ALPHA).numpy()
    labels = assign_secondary_structure(torch.as_tensor(helix)[None])[0]
    surface = C.sweep(helix, labels)

    assert np.isfinite(surface).all()
    assert surface.shape[1] == C.SECTION_POINTS
    # The surface is a sleeve around the splined chain: never further from it
    # than a half-width plus the ribbon's thickness, and genuinely that wide.
    path = C.catmull_rom(helix[:, C.CA_IDX], C.SAMPLES_PER_RESIDUE)
    gaps = np.linalg.norm(
        surface.reshape(-1, 1, 3) - path[None], axis=-1
    ).min(axis=1)
    assert gaps.max() < C.HELIX_WIDTH / 2 + C.HELIX_THICK
    assert gaps.max() > C.HELIX_WIDTH / 2 * 0.9


def test_strand_ends_in_an_arrowhead():
    labels = np.array(list("CC" + "E" * 8 + "CC"))
    sizes = C._section_sizes(labels, C.SAMPLES_PER_RESIDUE)
    body = sizes[4 * C.SAMPLES_PER_RESIDUE, 0]
    last = sizes[9 * C.SAMPLES_PER_RESIDUE : 10 * C.SAMPLES_PER_RESIDUE, 0]

    assert last[0] > body * 1.5  # barbs are wider than the strand
    assert last[-1] < body * 0.5  # and it tapers to a point
    assert np.all(np.diff(last) < 0)


def test_helix_is_drawn_wider_than_coil():
    labels = np.array(list("C" * 6 + "H" * 10 + "C" * 6))
    sizes = C._section_sizes(labels, C.SAMPLES_PER_RESIDUE)
    coil = sizes[1 * C.SAMPLES_PER_RESIDUE, 0]
    helix = sizes[11 * C.SAMPLES_PER_RESIDUE, 0]
    assert helix > coil * 3


def test_view_matrix_is_a_rotation_and_spreads_the_chain():
    helix = build_backbone(30, *ALPHA).numpy()
    ca = helix[:, C.CA_IDX]
    rot = C.view_matrix(ca)

    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-5)
    assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-5)

    seen = (ca - ca.mean(0)) @ rot.T
    spread = seen.std(axis=0)
    assert spread[0] >= spread[1] >= spread[2]


def test_grid_rejects_a_ca_trace(tmp_path):
    trace = torch.zeros(4, 16, 3)
    with pytest.raises(ValueError, match="four backbone atoms"):
        C.render_cartoon_grid(trace, out=tmp_path / "x.png")


def test_grid_writes_a_png(tmp_path):
    batch = torch.stack(
        [build_backbone(24, *ALPHA), build_backbone(24, *BETA)]
    )
    out = C.render_cartoon_grid(
        batch, batch, out=tmp_path / "cartoons.png", count=2
    )
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
