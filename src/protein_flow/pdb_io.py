"""Write generated backbones out as PDB files.

A generated structure is only a tensor of coordinates; writing it as PDB is
what makes it openable in PyMOL, ChimeraX, 3Dmol.js or any other molecular
viewer, and what lets a cartoon be drawn from it.

Residues are written as glycine, because the model generates backbone geometry
and no sequence: GLY is the one residue whose full heavy-atom set *is* the
backbone, so the file claims nothing that was not generated.

Secondary structure is written as HELIX/SHEET records taken from this package's
own DSSP implementation. Viewers that find those records use them instead of
guessing, so the cartoon shows the same assignment the metrics report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .cath import BACKBONE_ATOMS
from .metrics import assign_secondary_structure, is_full_backbone

RESIDUE = "GLY"


def _runs(labels: np.ndarray, code: str) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` index pairs of each run of ``code``."""
    hit = labels == code
    if not hit.any():
        return []
    padded = np.concatenate(([False], hit, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b - 1)) for a, b in zip(edges[::2], edges[1::2])]


def _ss_records(labels: np.ndarray) -> list[str]:
    """HELIX and SHEET records for one chain's per-residue labels."""
    lines = []
    for n, (start, end) in enumerate(_runs(labels, "H"), start=1):
        lines.append(
            f"HELIX  {n:>3} {n:>3} {RESIDUE} A {start + 1:>4}  "
            f"{RESIDUE} A {end + 1:>4}  1"
            f"{'':>30}{end - start + 1:>5}"
        )
    strands = _runs(labels, "E")
    for n, (start, end) in enumerate(strands, start=1):
        lines.append(
            f"SHEET  {n:>3} {'A':>3}{len(strands):>2} "
            f"{RESIDUE} A{start + 1:>4}  "
            f"{RESIDUE} A{end + 1:>4}  0"
        )
    return lines


def backbone_to_pdb(
    coords: torch.Tensor | np.ndarray,
    labels: np.ndarray | None = None,
    atoms: tuple[str, ...] = BACKBONE_ATOMS,
) -> str:
    """One backbone, shape ``(L, A, 3)``, as the text of a PDB file.

    ``labels`` is an optional ``(L,)`` array of ``H``/``E``/``C`` codes; pass
    ``None`` to leave secondary structure out of the file.
    """
    xyz = np.asarray(
        coords.detach().cpu() if isinstance(coords, torch.Tensor) else coords,
        dtype=float,
    )
    if xyz.ndim != 3 or xyz.shape[1] != len(atoms) or xyz.shape[2] != 3:
        raise ValueError(
            f"expected one backbone of shape (L, {len(atoms)}, 3); "
            f"got {xyz.shape}"
        )

    lines = list(_ss_records(labels)) if labels is not None else []
    serial = 1
    for res, residue in enumerate(xyz, start=1):
        for name, (x, y, z) in zip(atoms, residue):
            lines.append(
                f"ATOM  {serial:>5} {name:<4}{RESIDUE:>4} A{res:>4}    "
                f"{x:>8.3f}{y:>8.3f}{z:>8.3f}"
                f"{1.0:>6.2f}{0.0:>6.2f}          {name[0]:>2}"
            )
            serial += 1
    lines.append(f"TER   {serial:>5}      {RESIDUE} A{len(xyz):>4}")
    lines.append("END")
    return "\n".join(lines) + "\n"


def write_pdbs(
    coords: torch.Tensor,
    out_dir: str | Path,
    prefix: str = "backbone",
    limit: int | None = None,
    with_ss: bool = True,
) -> list[Path]:
    """Write a batch of backbones, shape ``(N, L, A, 3)``, as one file each."""
    if not is_full_backbone(coords):
        raise ValueError(
            "writing PDB needs all four backbone atoms; got shape "
            f"{tuple(coords.shape)}"
        )
    batch = coords if limit is None else coords[:limit]
    ss = assign_secondary_structure(batch) if with_ss else None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, structure in enumerate(batch):
        path = out_dir / f"{prefix}_{i:04d}.pdb"
        path.write_text(
            backbone_to_pdb(structure, None if ss is None else ss[i])
        )
        paths.append(path)
    return paths
