# Conditional DDPM for i-CLEVR

Conditional Denoising Diffusion Probabilistic Model (DDPM) for i-CLEVR-style multi-label image generation. The model receives one to three object labels, encodes them as a 24-dimensional multi-hot condition vector, and generates a 64x64 RGB image with a conditional U-Net.

## Results

| Split           | Conditions | Generated PNGs | Evaluator accuracy |
| --------------- | ---------: | -------------: | -----------------: |
| `test.json`     |         32 |             32 |         `0.930556` |
| `new_test.json` |         32 |             32 |         `0.928571` |

| `test.json` generations                                        | `new_test.json` generations                                            |
| -------------------------------------------------------------- | ---------------------------------------------------------------------- |
| ![Generated images for test.json](assets/readme/test_grid.png) | ![Generated images for new_test.json](assets/readme/new_test_grid.png) |

![Denoising process for red sphere, cyan cylinder, cyan cube](assets/readme/denoise_process.png)

## Architecture

The model is a classifier-free guided conditional U-Net denoiser inside a DDPM sampler. It receives a noisy image `x_t`, a timestep `t`, and a 24-dimensional object-condition vector, then predicts the Gaussian noise `epsilon_theta` that should be removed.

![Conditional DDPM architecture](assets/readme/architecture.svg)

Key model choices:

- `objects.json` defines 24 labels from 8 colors x 3 shapes.
- Each label set is encoded as a 24-dimensional multi-hot vector.
- The U-Net uses base channels `128` with channel multipliers `(1, 2, 2, 4)`.
- Timestep embeddings and condition embeddings are projected by MLPs, summed, and injected into every residual block.
- Self-attention is used at the `16x16` resolution and in the bottleneck.
- Training uses epsilon prediction with a cosine beta schedule over `1,000` timesteps.
- Sampling uses the EMA model by default and classifier-free guidance.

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
