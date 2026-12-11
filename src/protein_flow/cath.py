"""CATH protein backbone dataset: download, parse, cache.

The CATH non-redundant domain sets ship as a tarball of one PDB file per
structural domain, each holding every atom including sidechains. We keep the
**four backbone atoms** of each residue -- ``N``, ``CA``, ``C``, ``O`` -- which
is the standard backbone representation for structure generation: it fixes the
peptide plane, determines the phi/psi/omega torsions, and carries the carbonyl
oxygen that backbone hydrogen bonds are defined by. A residue is therefore a
``(4, 3)`` block and a domain a ``(L, 4, 3)`` array.

Parsing notes
-------------
*   Only ``ATOM`` records are read, and only the first altloc of each residue,
    so a residue contributes exactly one copy of each backbone atom.
*   A residue missing any of the four atoms is unusable and is treated as a
    break rather than silently filled in.
*   Residues are kept in file order. A chain change, a jump in numbering, or a
    peptide bond ``C(i)-N(i+1)`` far from its canonical 1.33 A means residues
    are missing from the model; those positions are recorded as **chain
    breaks**, so that a training crop is never a segment welded together
    across a hole in the structure.
*   Domains are cached as a single ``.npz`` of concatenated coordinates plus an
    index, which loads in a second and makes the 858 MB download a one-off.
"""

from __future__ import annotations

import logging
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence
from urllib.request import urlopen

import numpy as np

logger = logging.getLogger(__name__)

CATH_BASE = (
    "http://download.cathdb.info/cath/releases/latest-release/non-redundant-data-sets"
)

#: The four backbone atoms kept per residue, in this order.
BACKBONE_ATOMS: tuple[str, ...] = ("N", "CA", "C", "O")
#: Index of the C-alpha atom within a residue block.
CA_INDEX = 1

#: Canonical distance between consecutive C-alpha atoms, in angstrom.
CA_CA_DISTANCE = 3.80
#: Canonical peptide bond length C(i)-N(i+1), in angstrom.
PEPTIDE_BOND = 1.329
#: A peptide bond outside this range is treated as a chain break.
PEPTIDE_BOND_RANGE = (1.15, 1.55)
#: A C-alpha step outside this range is treated as a chain break.
CA_CA_RANGE = (3.0, 4.5)


@dataclass(frozen=True)
class Domain:
    """One CATH domain: its identifier and its backbone coordinates.

    ``coords`` has shape ``(L, A, 3)`` where ``A`` is the number of backbone
    atoms kept per residue. ``breaks`` holds the indices ``i`` such that
    residue ``i`` and ``i + 1`` are *not* bonded neighbours.
    """

    name: str
    coords: np.ndarray
    breaks: tuple[int, ...]

    @property
    def ca(self) -> np.ndarray:
        """The C-alpha trace alone, shape ``(L, 3)``."""
        return self.coords[:, CA_INDEX] if self.coords.ndim == 3 else self.coords

    def segments(self, min_length: int) -> list[np.ndarray]:
        """Split into maximally long gap-free runs of at least ``min_length``."""
        bounds = [0, *[b + 1 for b in self.breaks], len(self.coords)]
        return [
            self.coords[start:end]
            for start, end in zip(bounds[:-1], bounds[1:])
            if end - start >= min_length
        ]


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download_cath(cut: str = "S40", dest: str | Path = "data/cath") -> Path:
    """Fetch the CATH non-redundant domain tarball if it is not already present.

    Args:
        cut: ``"S40"`` (34,653 domains, 858 MB) or ``"S20"`` (15,043, 367 MB).
        dest: Directory to download into.

    Returns:
        Path to the local tarball.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    name = f"cath-dataset-nonredundant-{cut}.pdb.tgz"
    path = dest / name
    if path.exists():
        logger.info("Using cached tarball %s (%.0f MB)", path, path.stat().st_size / 1e6)
        return path

    url = f"{CATH_BASE}/{name}"
    logger.info("Downloading %s -> %s", url, path)
    tmp = path.with_suffix(".part")
    with urlopen(url) as response, open(tmp, "wb") as handle:  # noqa: S310
        total = int(response.headers.get("content-length", 0))
        read = 0
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            read += len(chunk)
            if total and read % (64 << 20) < (1 << 20):
                logger.info("  %5.1f%%", 100 * read / total)
    tmp.rename(path)
    logger.info("Downloaded %.0f MB", path.stat().st_size / 1e6)
    return path


# --------------------------------------------------------------------------- #
# PDB parsing
# --------------------------------------------------------------------------- #
def parse_backbone(
    lines: Sequence[str], atoms: Sequence[str] = BACKBONE_ATOMS
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Extract backbone coordinates and chain-break positions from ATOM records.

    Args:
        lines: Lines of a PDB file.
        atoms: Atom names to keep per residue, in output order.

    Returns:
        ``(coords, breaks)`` with ``coords`` of shape ``(L, len(atoms), 3)``.
        Only residues carrying every requested atom are returned; a residue
        dropped for a missing atom becomes a break.
    """
    wanted = {name: i for i, name in enumerate(atoms)}
    n_atoms = len(atoms)

    # Collect per residue, preserving file order.
    res_keys: list[tuple[str, int, str]] = []
    res_xyz: list[np.ndarray] = []
    res_seen: list[list[bool]] = []
    index_of: dict[tuple[str, int, str], int] = {}

    for line in lines:
        if not line.startswith("ATOM"):
            continue
        atom = line[12:16].strip()
        slot = wanted.get(atom)
        if slot is None:
            continue
        if line[16] not in (" ", "A"):  # altloc
            continue
        try:
            seq_num = int(line[22:26])
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue

        key = (line[21], seq_num, line[26])  # chain, number, insertion code
        pos = index_of.get(key)
        if pos is None:
            pos = len(res_keys)
            index_of[key] = pos
            res_keys.append(key)
            res_xyz.append(np.zeros((n_atoms, 3), dtype=np.float32))
            res_seen.append([False] * n_atoms)
        if not res_seen[pos][slot]:
            res_xyz[pos][slot] = (x, y, z)
            res_seen[pos][slot] = True

    complete = [i for i, seen in enumerate(res_seen) if all(seen)]
    if len(complete) < 2:
        return np.zeros((len(complete), n_atoms, 3), dtype=np.float32), ()

    coords = np.stack([res_xyz[i] for i in complete])
    keys = [res_keys[i] for i in complete]

    breaks = []
    ca = coords[:, wanted["CA"]] if "CA" in wanted else coords[:, 0]
    ca_steps = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    has_peptide = "C" in wanted and "N" in wanted
    if has_peptide:
        bond = np.linalg.norm(
            coords[1:, wanted["N"]] - coords[:-1, wanted["C"]], axis=1
        )

    lo_ca, hi_ca = CA_CA_RANGE
    lo_pb, hi_pb = PEPTIDE_BOND_RANGE
    for i in range(len(coords) - 1):
        dropped_between = complete[i + 1] != complete[i] + 1
        chain_changed = keys[i][0] != keys[i + 1][0]
        numbering_jumped = keys[i + 1][1] - keys[i][1] > 1 and keys[i + 1][2] == " "
        bad_ca = not (lo_ca <= ca_steps[i] <= hi_ca)
        bad_bond = has_peptide and not (lo_pb <= bond[i] <= hi_pb)
        if dropped_between or chain_changed or numbering_jumped or bad_ca or bad_bond:
            breaks.append(i)
    return coords, tuple(breaks)


def parse_ca_trace(lines: Sequence[str]) -> tuple[np.ndarray, tuple[int, ...]]:
    """C-alpha trace only, shape ``(L, 3)`` -- the earlier representation."""
    coords, breaks = parse_backbone(lines, atoms=("CA",))
    return coords.reshape(len(coords), 3), breaks


def iter_domains(
    tarball: str | Path,
    limit: int | None = None,
    atoms: Sequence[str] = BACKBONE_ATOMS,
) -> Iterator[Domain]:
    """Stream :class:`Domain` objects out of a CATH tarball without unpacking it."""
    count = 0
    with tarfile.open(tarball, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            text = handle.read().decode("utf-8", errors="replace").splitlines()
            coords, breaks = parse_backbone(text, atoms=atoms)
            if len(coords) < 2:
                continue
            yield Domain(name=Path(member.name).name, coords=coords, breaks=breaks)
            count += 1
            if limit is not None and count >= limit:
                return


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def build_cache(
    tarball: str | Path,
    cache_path: str | Path,
    min_length: int = 50,
    limit: int | None = None,
    atoms: Sequence[str] = BACKBONE_ATOMS,
) -> Path:
    """Parse every domain and store gap-free backbone segments in one ``.npz``.

    Only segments of at least ``min_length`` residues are kept, since shorter
    ones cannot supply a training crop.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    chunks: list[np.ndarray] = []
    names: list[str] = []
    lengths: list[int] = []
    domains = 0

    for domain in iter_domains(tarball, limit=limit, atoms=atoms):
        domains += 1
        for seg in domain.segments(min_length=min_length):
            chunks.append(seg)
            names.append(domain.name)
            lengths.append(len(seg))
        if domains % 5000 == 0:
            logger.info("parsed %d domains -> %d segments", domains, len(chunks))

    if not chunks:
        raise RuntimeError("No usable segments found; check the tarball.")

    coords = np.concatenate(chunks, axis=0)
    offsets = np.cumsum([0, *lengths])
    np.savez_compressed(
        cache_path,
        coords=coords,
        offsets=offsets.astype(np.int64),
        names=np.asarray(names),
        atoms=np.asarray(list(atoms)),
    )
    logger.info(
        "Cached %d segments from %d domains (%d residues, atoms=%s) -> %s",
        len(chunks),
        domains,
        len(coords),
        ",".join(atoms),
        cache_path,
    )
    return cache_path


def load_cache(cache_path: str | Path) -> tuple[list[np.ndarray], tuple[str, ...]]:
    """Load a cache written by :func:`build_cache`.

    Returns:
        ``(segments, atoms)`` -- a list of ``(L, A, 3)`` arrays and the atom
        names each residue block holds.
    """
    with np.load(cache_path, allow_pickle=False) as data:
        coords = data["coords"]
        offsets = data["offsets"]
        atoms = tuple(data["atoms"].tolist()) if "atoms" in data else ("CA",)
    segments = [coords[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    return segments, atoms
