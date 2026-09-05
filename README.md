# Helix Flow Matching

A compact, from-scratch **flow-matching** generative model that learns to produce
3D helices of shape `(N, L, 3)` — `N` samples, `L` residues, `xyz` per residue.
The velocity field is a small **transformer with rotary position embeddings (RoPE)**.

Two helices sampled from the trained model:

| | |
|---|---|
| ![learned helix](assets/learned_helix_after_pe.png) | ![learned helix](assets/learned_helix_after_pe2.png) |

## How it works

Rectified flow: draw noise `x0 ~ N(0, I)` and a data sample `x1`, interpolate on a
straight line, and regress the constant velocity that connects them.

```
x_t = t * x1 + (1 - t) * x0
v   = d(x_t)/dt = x1 - x0
```

The network learns `v(x_t, t)`. To generate, start from noise at `t=0` and
integrate the learned ODE to `t=1` with Euler steps.

## Install

```bash
pip install -e .        # or: pip install -r requirements.txt
```

## Usage

```python
from helix_flow import HelixFlowPipeline, Config

pipeline = HelixFlowPipeline(Config())
pipeline.train()
samples = pipeline.sample()      # (N, L, 3) in real coordinates
pipeline.save("checkpoints/helix.pt")
```

Or from the command line (training is compute-heavy — run it on a GPU):

```bash
python -m helix_flow train --device cuda --checkpoint checkpoints/helix.pt
python -m helix_flow sample --checkpoint checkpoints/helix.pt --out samples.png
```

## Project layout

```
src/helix_flow/
  config.py     # dataclass configs for data / model / train / sample
  data.py       # synthetic helix dataset + normalisation + plotting
  model.py      # RoPE transformer velocity predictor
  flow.py       # interpolation + ODE sampling
  pipeline.py   # HelixFlowPipeline: train / sample / save / load
  __main__.py   # CLI
tests/          # pytest unit tests
```

## Tests

```bash
pytest -q
```

## License

MIT
