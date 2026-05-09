# Conditional DDPM

Conditional Denoising Diffusion Probabilistic Model (DDPM) for i-CLEVR-style multi-label image generation.  
The model receives a set of object labels, encodes them as a 24-dimensional multi-hot condition vector, and generates a 64x64 RGB image with a conditional U-Net.

## Repository Layout

```text
src/ddpm/
  data.py        # JSON loading, label encoding, dataset class
  diffusion.py   # cosine schedule, DDPM loss, reverse sampling
  model.py       # conditional U-Net
  train.py       # training loop and checkpointing
  sample.py      # image generation and grid outputs
  evaluate.py    # evaluator runner
  evaluator.py   # classifier wrapper
metadata/
  objects.json
  train.json
  test.json
  new_test.json
requirements.txt
pyproject.toml
```

## Setup

Use `uv` with Python 3.12:

```bash
uv sync --python 3.12
```

The PyTorch dependencies are pinned to CUDA 12.8 wheels in `pyproject.toml`.

## Data

Download and extract the public GeNeVA/i-CLEVR archive from Microsoft Download Center:

```bash
./download_data.sh
```

Expected local layout after extraction:

```text
data/
  GeNeVA-v1.zip
  GeNeVA-v1/
  i-CLEVR/
    CLEVR_train_000000_0.png
    ...
```

## Train

```bash
uv run python -m ddpm.train \
  --data-root data \
  --epochs 250 \
  --batch-size 128 \
  --base-channels 128 \
  --timesteps 1000
```

Checkpoints are written to `checkpoints/`.

## Sample

Generate the required test images and grids from a trained checkpoint:

```bash
uv run python -m ddpm.sample \
  --checkpoint checkpoints/latest.pt \
  --split all \
  --denoise-process \
  --output-dir images \
  --batch-size 32 \
  --guidance-scale 2.5
```

This creates:

- `images/test/000.png` through `images/test/031.png`
- `images/new_test/000.png` through `images/new_test/031.png`
- `images/test_grid.png`
- `images/new_test_grid.png`
- `images/denoise_process.png`

## Evaluate

Place the provided evaluator weight at `checkpoint.pth` in the repo root, or
pass a different path with `--evaluator-checkpoint`.

```bash
uv run python -m ddpm.evaluate \
  --split test \
  --images-dir images \
  --evaluator-checkpoint checkpoint.pth

uv run python -m ddpm.evaluate \
  --split new_test \
  --images-dir images \
  --evaluator-checkpoint checkpoint.pth
```

The evaluator expects normalized `(N, 3, 64, 64)` tensors and 24-dimensional
multi-hot labels.
