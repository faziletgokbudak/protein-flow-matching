# Protein Backbone Flow Matching

> **A personal project** — not affiliated with or endorsed by any employer or
> organisation, and not a maintained library.

A compact, from-scratch **flow-matching** generative model that produces protein
backbones. Each residue is its four backbone atoms — **N, CA, C, O** — so a
structure is `(N, L, 4, 3)`: `N` samples, `L` residues, 4 atoms, `xyz` each. The
velocity field is a **transformer with rotary position embeddings (RoPE)**,
trained on real protein structures from **CATH**.

Four atoms is the standard backbone representation, and it is what makes the
model's output checkable. Those atoms fix the peptide plane, determine the
phi/psi/omega torsions, and carry the carbonyl oxygen that backbone hydrogen
bonds are defined by — so generated structures can be scored with a real
Ramachandran plot and real DSSP secondary structure, not an approximation. RoPE
indexes residues, so sequence position is encoded once per residue and the 12
values at that position move together.

Generation is **unconditional**: there is no sequence input, so the model learns
one distribution over backbone geometry rather than folding a given sequence.

## Results

Trained unconditionally on 64-residue CATH S40 crops: 30,000 steps, batch 256,
8 transformer blocks / 8 heads / width 256, ~126 min on one (shared) A100. The
numbers below come from **1024 generated backbones** (200 Euler steps from
noise) against **1024 held-out CATH crops** drawn from segments the model never
trained on.

![Generated and real backbones, cartoon representation](assets/cartoons.png)

Helices are drawn as coiled ribbons, strands as arrows and everything else as
a thin tube, from this package's own DSSP assignment — the same one the table
below scores. Six structures per row, picked at matched percentiles of
secondary-structure content so the two rows are chosen by one rule, and drawn
at a shared scale. Generated backbones are also written out as PDB files
(`assets/pdb/`), so they open in PyMOL or ChimeraX directly.

Nothing in the loss knows what a bond length is — the model only ever sees a
velocity target — so bonded geometry has to be learned from the data. It is:

![Geometry and secondary-structure comparison](assets/metrics.png)

| metric | generated | CATH (real) |
|---|---|---|
| C&alpha;–C&alpha; distance (Å) | 3.778 ± 0.065 | 3.809 ± 0.032 |
| N–C&alpha; bond (Å) | 1.443 | 1.460 |
| C&alpha;–C bond (Å) | 1.514 | 1.526 |
| C=O bond (Å) | 1.221 | 1.232 |
| peptide C–N bond (Å) | 1.322 | 1.331 |
| *trans* &omega; (%) | 99.995 | 99.932 |
| radius of gyration (Å) | 13.77 | 13.97 |
| C&alpha; clash fraction | 0.0015 | 0.0000 |
| all-atom backbone clash fraction | 0.0000 | 0.0000 |
| helix (DSSP, %) | 30.1 | 35.5 |
| strand (DSSP, %) | 1.4 | 10.0 |
| coil (DSSP, %) | 68.5 | 54.5 |

Every bond lands within ~1% of its canonical value, the peptide bond is
essentially always *trans*, and the chains are as compact as real domains of the
same length. Secondary structure is scored with a real
[DSSP](https://doi.org/10.1002/bip.360221211) hydrogen-bond calculation on the
generated N/C&alpha;/C/O atoms, not a C&alpha; approximation.

The torsion distribution is the sharpest check, since it is never supervised
directly:

![Ramachandran density, generated vs real](assets/angles.png)

The generated density reproduces the &alpha;-R and &beta; basins in the right
places and leaves the sterically forbidden &phi; > 0 region mostly empty — all
of it inferred from Cartesian coordinates alone.

**Where it falls short.** Strand content is 1.4% against 10% in real data: the
model builds helices and loops well but rarely commits to the long-range
register a &beta;-sheet needs, which is the hardest thing to get from a short
run. Bond lengths are also systematically ~1% short and twice as dispersed as
real ones, and a thin diffuse background remains across the Ramachandran plane.
All three are the expected signature of a 2-hour run; this is a reference
implementation, not a trained-out model.

## The data

[CATH](https://www.cathdb.info/) (**C**lass, **A**rchitecture, **T**opology,
**H**omologous superfamily) classifies protein domains — compact,
independently-folding units chopped out of PDB chains. This uses the **S40
non-redundant set**, where no two domains share more than 40% sequence identity,
so the model sees fold diversity rather than many near-copies of the same
well-studied protein.

| | |
|---|---|
| Domains in the tarball | 34,653 |
| Domains contributing ≥1 segment | 28,357 |
| Gap-free segments (≥50 residues) | 36,422 |
| Residues | 3,910,489 |
| Segments usable at L=64 | 28,380 (1,670,970 distinct crops) |

Measured on the parsed data, against the canonical values:

| bond | measured | canonical |
|---|---|---|
| N–CA | 1.459 ± 0.015 Å | 1.458 |
| CA–C | 1.524 ± 0.014 Å | 1.525 |
| C=O | 1.232 ± 0.012 Å | 1.231 |
| C–N (peptide) | 1.329 ± 0.013 Å | 1.329 |
| CA–CA | 3.805 ± 0.038 Å | 3.80 |
| ω (trans) | 178.9° median, 0.07% cis | ~0.05% cis |

Preprocessing is deliberately strict about **chain breaks**. Crystallographers
cannot always resolve every residue, so deposited models have holes; reading a
domain as one continuous chain would weld across them and manufacture backbones
that bend in ways no protein does. A break is declared when the chain changes,
the numbering jumps, the CA step leaves 3.0–4.5 Å, or the peptide bond leaves
1.15–1.55 Å, and a residue missing any of its four atoms is dropped rather than
filled in. 6,581 domains split into more than one segment this way, and a
training crop never spans a break.

```bash
python -c "
from protein_flow.cath import download_cath, build_cache
tar = download_cath(cut='S40', dest='data/cath')   # 858 MB
build_cache(tar, 'data/cath_bb_S40.npz')            # 149 MB, parse once
"
```

## How it works

Rectified flow: draw noise `x0 ~ N(0, I)` and a data sample `x1`, interpolate on
a straight line, and regress the constant velocity that connects them.

```
x_t = t * x1 + (1 - t) * x0
v   = d(x_t)/dt = x1 - x0
```

The network learns `v(x_t, t)`. To generate, start from noise at `t=0` and
integrate the learned ODE to `t=1` with Euler steps.

## What proteins required that a synthetic helix did not

The project started as a flow-matching model for a single jittered 3D helix.
Each change below is a correctness issue rather than a tuning preference.

**Four atoms per residue.** A helix is a curve, so one point per position
sufficed. A protein backbone is a chain of rigid peptide planes, and a single
point per residue cannot express the torsions that define its conformation or
the hydrogen bonds that hold its secondary structure together. Each sequence
position now carries 12 values.

**Normalisation must be isotropic.** The helix version normalised each of x, y
and z by its own mean and standard deviation. For proteins that is wrong twice
over: a deposited structure's position and orientation are arbitrary, so the
per-axis means are not a property of proteins at all; and scaling three axes by
different factors is an *anisotropic* map that stretches the molecule and breaks
the covalent bond lengths, which are rigid. Each crop is instead centred on its
own centroid and divided by a single global scalar.

**Random rotations during training.** The network is not SE(3)-equivariant, so
without augmentation it spends capacity memorising the orientations the PDB
happens to contain. Every crop is drawn with a uniformly random rotation from
SO(3), applied to all four atoms of every residue together so the peptide
geometry is untouched.

**Sharper time conditioning.** The helix model concatenated the raw scalar `t`
to every token and mixed it back with one linear layer — a single number inside
a 128-wide representation. The protein model uses a sinusoidal embedding of `t`
through a small MLP, added to every token.

**Capacity and attention heads.** A jittered helix is one mode a small network
can memorise. A 64-residue stretch of real backbone has to represent helices,
sheets, their packing, and the loops between them. The model is 8 blocks of
width 256 with 8 heads (6.85M parameters), against 4 blocks of width 128 with a
single head.

The original settings remain the defaults in `ModelConfig`, so the helix
configuration is still reproducible; `protein_config()` is what raises them.

## Evaluation

Every metric is invariant to rotation and translation, so generated and real
backbones are compared without alignment. Generated samples are measured against
**held-out** CATH segments — 5% of segments are excluded from training entirely,
split by segment so no evaluation backbone appears in training in any shifted
form.

- **Covalent bond lengths** — N–CA, CA–C, C=O and the peptide C–N. The peptide
  bond is the sharpest single test of whether a generated chain is chemically a
  chain at all.
- **Torsions** — phi, psi and omega, shown as a **Ramachandran plot**. Real
  backbones occupy the right-handed alpha-helix basin near (-57, -47), the
  beta-sheet region near (-120, +130), and a sparse left-handed island; the
  rest of the plane is close to forbidden.
- **Trans fraction** — real peptide bonds are >99% trans.
- **Clashes** — CA pairs within 3.5 Å, and all backbone atom pairs within 2.0 Å,
  counted only between residues at least 2 apart in sequence.
- **Radius of gyration** — separates compact folds from collapsed blobs and
  extended strings.
- **Secondary structure** — real **DSSP** (Kabsch & Sander, 1983): the
  electrostatic hydrogen-bond energy between backbone N–H and C=O, with the
  amide hydrogen placed where DSSP places it, then DSSP's helix and bridge
  patterns.

Three caveats, stated plainly:

*Cropping suppresses beta-sheet.* DSSP can only call a strand when its
hydrogen-bonding partner is present, and a 64-residue window cuts the
long-range pairings that sheets often rely on. Measured on real CATH: 17.6%
strand on full segments, 12.3% on 64-residue crops. Nothing is wrong — but the
figure to compare a generated backbone against is the real number *at the same
crop length*, which is what the evaluation does.

*Designability is not measured.* Whether a sequence exists that folds to a
generated shape requires an inverse-folding and structure-prediction round trip
(for example ProteinMPNN followed by ESMFold). That is not implemented here, so
nothing in this repository should be read as a designability claim.

*The C-alpha path is a fallback.* If the dataset is built with `atoms=('CA',)`
the model still runs, but DSSP and the Ramachandran plot are unavailable from
C-alpha positions alone, and secondary structure falls back to the P-SEA
distance criteria (Labesse et al., 1997), which is an approximation.

## Install

```bash
pip install -e .        # or: pip install -r requirements.txt
```

## Usage

```python
from protein_flow import ProteinFlowPipeline, protein_config

pipeline = ProteinFlowPipeline(protein_config(num_residues=64))
pipeline.train()
samples = pipeline.sample()          # (N, 64, 4, 3) in angstrom
pipeline.save("checkpoints/protein.pt")
```

From the command line (training is compute-heavy — run it on a GPU):

```bash
python scripts/train_protein.py \
    --cache data/cath_bb_S40.npz \
    --steps 30000 --batch-size 256 --residues 64 \
    --device cuda --out runs/protein
```

This writes the checkpoint, a metric table, and the three figures above.

The synthetic helix pipeline is still present and unchanged:

```bash
python -m protein_flow train --device cuda --checkpoint checkpoints/helix.pt
```

## Project layout

```
src/protein_flow/
  cath.py             # CATH download, N/CA/C/O parsing, chain breaks, cache
  protein_data.py     # fixed-length crops, isotropic scaling, SO(3) augmentation
  protein_config.py   # configuration for the protein run
  protein_pipeline.py # training loop: mini-batch, cosine schedule, EMA, eval
  metrics.py          # bonds, torsions, clashes, Rg, DSSP secondary structure
  render.py           # the comparison figures
  model.py            # RoPE transformer velocity predictor
  flow.py             # interpolation + ODE sampling
  cartoon.py          # ribbon/arrow/tube cartoon rendering, matplotlib only
  pdb_io.py           # write generated backbones as PDB (opens in PyMOL)
  config.py           # base configuration dataclasses
  data.py             # normalisation stats + synthetic helix sanity target
  helix_pipeline.py   # synthetic helix pipeline (the toy the project began as)
scripts/
  train_protein.py    # train on CATH, evaluate, write figures and PDBs
tests/                # pytest unit tests
assets/               # README figures, and eight generated backbones as PDB
```

## Tests

```bash
pytest -q
```

The metric tests check against geometry whose answer is known independently,
not against previously recorded output. Ideal backbones are **built from
textbook internal coordinates** (bond lengths, bond angles, and chosen
phi/psi/omega) and the torsions are then measured back, so the sign conventions
are pinned to the literature rather than to whatever the code happens to
produce.

Two of those tests exist because the corresponding bugs were real:

- **Torsion signs.** The widely copied dihedral formula returns the opposite
  convention to the one phi/psi are quoted in. Uncaught, it mirrors every
  structure the metric describes — an alpha-helix would be reported at
  (+57, +47), which is the left-handed basin.
- **The secondary-structure run-length filter** (on the C-alpha fallback path)
  has to be applied in window space: an isolated spurious window is already
  five residues long and passes a five-residue minimum unchallenged.

## License

MIT
