"""Checks on PDB export.

The strongest available check is a round trip: a file written here is read
back by this package's own PDB parser -- the one already validated against
real CATH files -- and must give the coordinates it was written from, to the
three decimal places the format stores.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from protein_flow.cath import parse_backbone
from protein_flow.metrics import assign_secondary_structure
from protein_flow.pdb_io import _runs, backbone_to_pdb, write_pdbs

from test_metrics import build_backbone

ALPHA = (-57.0, -47.0)


def test_runs_finds_inclusive_spans():
    labels = np.array(list("CHHHCCEEC"))
    assert _runs(labels, "H") == [(1, 3)]
    assert _runs(labels, "E") == [(6, 7)]
    assert _runs(labels, "X") == []


def test_round_trip_through_our_own_parser():
    helix = build_backbone(20, *ALPHA)
    text = backbone_to_pdb(helix)
    parsed, breaks = parse_backbone(text.splitlines())

    assert len(breaks) == 0
    back = torch.as_tensor(np.asarray(parsed), dtype=helix.dtype)
    assert back.shape == helix.shape
    assert (back - helix).abs().max() < 1e-3


def test_helix_records_match_the_dssp_assignment():
    helix = build_backbone(24, *ALPHA)
    labels = assign_secondary_structure(helix[None])[0]
    text = backbone_to_pdb(helix, labels)

    records = [ln for ln in text.splitlines() if ln.startswith("HELIX")]
    assert len(records) == len(_runs(labels, "H")) == 1

    start, end = _runs(labels, "H")[0]
    # Columns are fixed-width: initSeqNum is 22-25, endSeqNum is 34-37.
    assert int(records[0][21:25]) == start + 1
    assert int(records[0][33:37]) == end + 1


def test_atom_records_are_fixed_width():
    helix = build_backbone(4, *ALPHA)
    atoms = [
        ln for ln in backbone_to_pdb(helix).splitlines() if ln.startswith("ATOM")
    ]
    assert len(atoms) == 16
    for n, line in enumerate(atoms, start=1):
        assert int(line[6:11]) == n
        assert line[17:20] == "GLY"
        assert line[21] == "A"
        float(line[30:38]), float(line[38:46]), float(line[46:54])
    assert [ln[12:16].strip() for ln in atoms[:4]] == ["N", "CA", "C", "O"]


def test_write_pdbs_rejects_a_ca_trace(tmp_path):
    with pytest.raises(ValueError, match="four backbone atoms"):
        write_pdbs(torch.zeros(2, 10, 3), tmp_path)


def test_write_pdbs_writes_one_file_each(tmp_path):
    batch = build_backbone(12, *ALPHA)[None].repeat(3, 1, 1, 1)
    paths = write_pdbs(batch, tmp_path, prefix="gen", limit=2)
    assert [p.name for p in paths] == ["gen_0000.pdb", "gen_0001.pdb"]
    assert all(p.read_text().rstrip().endswith("END") for p in paths)
