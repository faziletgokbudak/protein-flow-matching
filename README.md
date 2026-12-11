# Protein Backbone Flow Matching

> **A personal project** — not affiliated with or endorsed by any employer or
> organisation, and not a maintained library.

A compact, from-scratch **flow-matching** generative model that produces protein
backbones. Each residue is its four backbone atoms — **N, CA, C, O** — so a
structure is `(N, L, 4, 3)`: `N` samples, `L` residues, 4 atoms, `xyz` each. The
velocity field is a **transformer with rotary position embeddings (RoPE)**,
trained on real protein structures from **CATH**.

Generation is **unconditional**: there is no sequence input, so the model learns
one distribution over backbone geometry rather than folding a given sequence.

## Preliminary Results

Trained on 64-residue CATH S40 crops: 30,000 steps, batch 256, 8 transformer
blocks / 8 heads / width 256, about two hours on one (shared) A100. Both figures
compare **1024 generated backbones** against **1024 held-out CATH crops** from
segments the model never saw.

![Generated and real backbones, cartoon representation](assets/cartoons.png)

Helices are drawn as coiled ribbons, strands as arrows and everything else as a
thin tube. Six per row, picked at matched percentiles of secondary-structure
content so both rows are chosen by one rule, and drawn at a shared scale.

![Geometry and secondary-structure comparison](assets/metrics.png)

Nothing in the loss knows what a bond length is — the model only ever sees a
velocity target — so the 3.8 Å C-alpha spacing and the compactness of a real
domain are both learned from the data. The model builds helices and loops well
but rarely commits to the long-range register a β-sheet needs, which is the
clearest thing a longer run would improve.

Generated backbones are also written out as PDB files (`assets/pdb/`), so they
open in PyMOL or ChimeraX directly.

## The data

[CATH](https://www.cathdb.info/) (**C**lass, **A**rchitecture, **T**opology,
**H**omologous superfamily) classifies protein domains — compact,
independently-folding units chopped out of PDB chains. This uses the **S40
non-redundant set**, where no two domains share more than 40% sequence identity,
so the model sees fold diversity rather than many near-copies of the same
well-studied protein: 34,653 domains, about 3.9 million residues.

Preprocessing is strict about **chain breaks**. Crystallographers cannot always
resolve every residue, so deposited models have holes; reading a domain as one
continuous chain would weld across them and manufacture backbones that bend in
ways no protein does. A break is declared when the chain changes, the numbering
jumps, the CA step leaves 3.0–4.5 Å, or the peptide bond leaves 1.15–1.55 Å, and
a residue missing any of its four atoms is dropped rather than filled in. A
training crop never spans a break.

```bash
python -c "
from protein_flow.cath import download_cath, build_cache
tar = download_cath(cut='S40', dest='data/cath')   # 858 MB
build_cache(tar, 'data/cath_bb_S40.npz')           # 149 MB, parse once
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

Two things the representation forces. **Normalisation has to be isotropic**:
each crop is centred on its own centroid and divided by a single global scalar,
because scaling x, y and z by different factors would stretch the molecule and
break the rigid C-alpha spacing. And because the model is not SE(3)-equivariant,
every crop is drawn with a **uniformly random rotation** — a deposited
structure's orientation is an artefact of how the file was written.

## Install

```bash
pip install -e .        # or: pip install -r requirements.txt
```

## Usage

```python
from protein_flow import FlowPipeline, default_config

pipeline = FlowPipeline(default_config(num_residues=64))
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

This writes the checkpoint, the two figures above, and a handful of PDB files.

## Project layout

```
src/protein_flow/
  cath.py       # CATH download, N/CA/C/O parsing, chain breaks, cache
  data.py       # fixed-length crops, isotropic scaling, SO(3) augmentation
  config.py     # every tunable, as frozen dataclasses
  pipeline.py   # training loop: mini-batch, cosine schedule, EMA, eval
  model.py      # RoPE transformer velocity predictor
  flow.py       # interpolation + ODE sampling
  metrics.py    # C-alpha spacing, compactness, clashes, DSSP structure
  cartoon.py    # ribbon/arrow/tube cartoon rendering, matplotlib only
  render.py     # the comparison figure
  pdb_io.py     # write generated backbones as PDB
scripts/
  train_protein.py   # train on CATH, sample, write figures and PDBs
tests/          # pytest unit tests
assets/         # README figures, and eight generated backbones as PDB
```

## Tests

```bash
pytest -q
```

Reference structures are **built from textbook internal coordinates** (ideal
bond lengths, bond angles and chosen torsions), so each metric is compared
against an independently known answer rather than against previously recorded
output.

## License

MIT
