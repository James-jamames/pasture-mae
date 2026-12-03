# Pasture Segmentation in Goiás with a Spatial-Temporal Masked Autoencoder

Binary pasture segmentation from Landsat ARD imagery for the state of Goiás,
Brazil. The approach combines:

1. **Self-supervised pretraining** of a spatial-temporal CNN with a masked
   autoencoder (MAE) on unlabeled 224×224 chips.
2. **Point-supervised fine-tuning** for segmentation: the network predicts a
   full chip, but the loss is computed only at the single pixel whose label is
   known.
3. **Final evaluation** against MapBiomas Collection 6 labels at the sample
   points.

## Data acquisition

Copy `.env.example` to `.env`, fill in the LAPIG credentials, and run:

```bash
uv run python 00_download_data.py
```

The script downloads the Brazil-wide MapBiomas CSV to a temporary file, filters
it to Goiás, and leaves only
`data/goias_pontos_validacao_pastagem_mapbiomas_col6.csv`. It also downloads the
42 bimonthly `_m_` files for the 46 tiles using `rsync` over SSH. Use
`--skip-tiles`, `--skip-samples`, `--limit-tiles N`, or `--force` as needed.
The real `.env` is gitignored and never committed.

## Data

### Landsat ARD tiles (2020)

The study area is covered by 46 Landsat Analysis Ready Data (ARD) tiles,
selected by intersecting the official Goiás boundary with the 1°×1° tile grid.
The tile IDs are listed in `data/goias_tiles.txt`.

| Property | Value |
|---|---|
| Tiles | 46 (1°×1°, named by their NE corner, e.g. `048W_14S`) |
| Raster size | 4004 × 4004 px per band |
| Spatial resolution | 0.00025° (~30 m) |
| CRS | EPSG:4326 |
| Period | 2020 |
| Temporal composites | 6 bimonthly periods |
| Bands | blue, green, red, nir, swir1, swir2, thermal |

The six bimonthly periods are January–February, March–April, May–June,
July–August, September–October, and November–December. Each tile therefore
provides a `(6 time steps × 7 bands)` input stack per pixel.

Files follow the pattern

```text
<band>_glad.swa.ard2_{m|p50}_30m_s_<start>_<end>_go_epsg.4326_v1.tif
```

- `m` — bimonthly composite (the main input series; downloaded by default).
- `p50` — annual 2020 composite (optional reference, not downloaded by default).
- The pipeline uses 42 files per tile (7 bands × 6 bimonthly composites); the
  optional annual composites add 7 files per tile.

The tiles are stored under `data/tiles/<tile_id>/`. The entire `data/`
directory is gitignored and never committed (~12 GB for the bimonthly files;
~13.9 GB if the annual `p50` files are included). They were obtained from the
LAPIG archive.

### Samples and labels

The samples are the MapBiomas Collection 6 pasture validation points. The
Brazil-wide file contains 136,913 points; after filtering to Goiás, 1,709
points remain in
`data/goias_pontos_validacao_pastagem_mapbiomas_col6.csv`.
`00_download_data.py` fetches the Brazil-wide CSV to a temporary file, filters
it by `uf == "GO"`, and keeps only this final Goiás file.

| Class (`class_2020`) | Points |
|---|---|
| Pastagem Cultivada | 437 |
| Não Pastagem | 1,272 |
| **Total** | **1,709** |

The dataset is imbalanced: pasture represents about 26% of the Goiás samples.
This must be taken into account during training and evaluation.

Each point has the following fields:

| Column | Description |
|---|---|
| `id` | Validation point identifier |
| `class_2020` | Target label (pasture / non-pasture) |
| `campanha` | MapBiomas validation campaign |
| `lat`, `long` | Coordinates in decimal degrees (WGS84) |
| `arcodesmat` | Arc of deforestation flag |
| `amaz_legal`, `matopiba` | Biome/program flags |
| `bioma` | Biome |
| `cd_geocmu` | Municipality code |
| `uf` | State abbreviation |

The state filter uses the `uf` field (`uf == "GO"`), which is the
authoritative state label in the dataset. A spatial cross-check against the
full-resolution IBGE Goiás boundary agreed to within 50 m.

Twenty-one points have NoData (255) at the label pixel in every band and date.
They are dropped during downstream chip generation, leaving **1,688 samples**
(437 pasture / 1,251 non-pasture).

### Chips

All chips are **224 × 224 pixels** (6.72 km × 6.72 km at 30 m).

- **Pretraining chips:** produced from the 46 tiles with overlapping sliding
  windows. They are unlabeled and used only by the masked autoencoder.
- **Downstream chips:** four chips are generated per labeled point (four
  training examples per sample). The labeled point is placed at a **random
  position inside each chip**, rather than always at the center, so the model
  cannot rely on the label always being in the middle of the chip.

`data/chips/` is populated by `01_generate_chips.py` (see
[Chip generation](#chip-generation)).

## Method

### 1. Masked autoencoder pretraining

A two-stream spatial-temporal 3D CNN encoder is pretrained as a masked
autoencoder on the unlabeled chips. The **spatial stream** processes the six
static frames; the **temporal stream** processes central frame differences.
Both use 16×16 patch embeddings and residual 3D convolutions; their features
are fused and decoded back to the full chip. A random spatiotemporal mask (60%
by default) is applied with learnable mask tokens, and the loss is computed
only on masked valid pixels.

### 2. Point-supervised fine-tuning

The pretrained two-stream encoder is adapted with **LoRA on its Conv3d
layers**, while a new, comparably deep annual decoder is trained from scratch.
The decoder predicts one annual 224×224 pasture map per chip by averaging the
six date logits. Unlike standard semantic segmentation training, no
segmentation masks are used. Each downstream chip carries the label of exactly
one pixel, and the loss is computed **only at that pixel**; predictions at all
other locations are ignored.

Because the labeled pixel appears at random positions across the four chips of
a sample, the model must learn to classify the pixel from its local
spatial-temporal context rather than from its position in the chip. Tiles are
never shared between train, validation, and test, so all four chips of a sample
stay in the same split.

### 3. Evaluation

At the end of downstream training, the predictions at the labeled points are
compared with the MapBiomas Collection 6 classification. The evaluation
reports point-level binary metrics (accuracy, precision, recall, F1, and the
confusion matrix). Train/validation/test splits and the exact evaluation
protocol are defined in the training configuration.

## Chip generation

One script generates both datasets:

```bash
# Unlabeled overlapping chips for MAE pretraining (25% overlap by default)
uv run python 01_generate_chips.py mae

# Four point-supervised chips per sample
uv run python 01_generate_chips.py downstream
```

Useful flags: `--limit-tiles N` and `--limit-samples N` for smoke tests,
`--overwrite` to regenerate, `--stride` for the MAE overlap, and
`--chips-per-sample` for the downstream count.

Outputs:

```text
data/chips/selfsupervised/
  shards/<tile>.npy      # (N, 7, 6, 224, 224) uint8
  index.csv              # tile, row, col, shard offset, NoData fraction
  stats.json             # per-band mean/std over valid pixels
  metadata.json
  parts/                 # per-tile pieces used for resume

data/chips/downstream/
  shards/<tile>.npy      # (N, 7, 6, 224, 224) uint8
  index.csv              # sample, class, label row/col, shard offset
  dropped.csv            # samples with NoData at the label pixel
  stats.json
  metadata.json
```

Chips keep the raw uint8 values and NoData = 255. Normalization and masking
belong in the training `Dataset`; `stats.json` provides the per-band means and
standard deviations. Shards are memory-mappable for PyTorch:

```python
import numpy as np

shard = np.load("data/chips/downstream/shards/048W_14S.npy", mmap_mode="r")
chip = shard[offset]  # (7, 6, 224, 224) uint8
```

Full runs produce **26,404 pretraining chips (~55.6 GB; 92 chips skipped for
more than 50% NoData)** and **6,752 downstream chips (~14.2 GB)**.

## MAE pretraining

`02_train_mae.py` trains the two-stream MAE:

```bash
# All chips
uv run python 02_train_mae.py --num-chips 0 --epochs 50 --batch-size 8 --amp auto

# Quick CPU subset
uv run python 02_train_mae.py --num-chips 64 --epochs 1 --batch-size 2 \
  --num-workers 0 --device cpu --max-steps 20
```

`--num-chips 0` uses all 26,404 chips; a positive value selects that many
randomly with `--seed`. The script auto-selects CUDA and falls back to CPU.
Outputs under `output/mae/`:

- `metrics.csv` — per-epoch training/validation metrics.
- `metrics.json` — final masked MSE/MAE/RMSE/PSNR, per-band RMSE/MAE, config,
  split sizes, parameter count, and peak memory.
- `final_model.pt` — best pretrained **full model** plus `model_config`,
  `data_config`, and final metrics; use this for downstream fine-tuning.
- `encoder.pt` — encoder-only weights (`spatial_*`, `temporal_*`, `fusion`,
  positional/mask-token parameters) plus the same configs.
- `best.pt`, `last.pt` — training checkpoints (including optimizer state).
- `visuals/*.png` — five random chips, six dates each, original vs
  reconstruction.
- `selected_indices.npy`, `train_indices.npy`, `val_indices.npy`,
  `config.json`.

Loading the exported model later:

```python
import torch

checkpoint = torch.load("output/mae/final_model.pt", map_location="cpu", weights_only=False)
state_dict = checkpoint["model"]
model_config = checkpoint["model_config"]  # dim, patch, depths, ...
data_config = checkpoint["data_config"]    # bands, dates, mean/std, normalization
```

MSE/MAE/RMSE/PSNR are computed on masked valid pixels using reflectance in
[0, 1] after denormalization; the training loss is in normalized space. The
default model has ~4M parameters and fits comfortably in 10 GB with batch 8; a
CPU smoke run used ~1.1 GB.

## Downstream fine-tuning

`03_train_downstream.py` adapts the pretrained encoder with LoRA and trains a
new annual decoder:

```bash
uv run python 03_train_downstream.py \
  --encoder output/mae_cpu/encoder.pt \
  --epochs 30 --batch-size 8 --amp auto
```

- **Tile-level split:** 20% test, then 70/30 train/validation from the rest.
  Every chip of a tile stays in one split; seed 42 gives
  940 train / 410 validation / 338 test samples.
- **LoRA:** rank 8, alpha 16 on every encoder `Conv3d`; the base encoder is
  frozen. `--lora-rank 0` freezes it completely.
- **New decoder:** a 4-block 3D CNN at the encoder width, producing one annual
  2020 pasture map per chip.
- **Loss:** BCE only at the labelled point; automatic positive-class weighting.
- **Metrics:** chip- and sample-level accuracy, precision, recall, F1, and
  balanced accuracy.
- **Visuals:** five held-out test samples with the annual 2020 composite and the
  predicted pasture mask overlaid.

Outputs under `output/downstream/`:

- `metrics.csv` and `metrics.json` — training history plus validation/test
  metrics.
- `best.pt` and `final_model.pt` — best/final LoRA + decoder checkpoints.
- `split.json` — tile lists and split counts.
- `test_predictions.csv` — sample-level test probabilities.
- `visuals/*.png` — five annual test segmentations.

## Hyperparameter experiments

`04_run_experiments.py` orchestrates the professor's comparison:

- **Stage 0:** full-size MAE pretraining on all 26,404 chips for 20 epochs.
  If interrupted, it resumes from `output/mae/last.pt`.
- **Stage 1:** 10 downstream runs with the same encoder and tile split,
  10 epochs × 200 steps/epoch, validation every 2 epochs, full test.
- Incomplete downstream runs restart from the beginning; completed runs are
  skipped. `--max-minutes` limits the downstream suite; the full MAE is
  resumable and not time-capped.

| Axis | Variants |
|---|---|
| initialization | default, Xavier, Kaiming |
| learning rate | 1e-3, 1e-4 |
| LR schedule | cosine, step |
| optimizer | AdamW, Adam, RMSProp |
| momentum | 0.9, 0.99 |
| regularization | weight decay 0.01/0.1, dropout 0.2 |

```bash
# smoke test using the current encoder (no full pretraining)
uv run python 04_run_experiments.py --smoke --skip-pretrain \
  --encoder output/mae_cpu/encoder.pt \
  --device cpu --amp off --num-workers 0

# cloud run
uv run python 04_run_experiments.py \
  --pretrain --mae-epochs 20 --max-minutes 120
```

Heavy per-run artifacts go to `output/experiments/<run>/` (gitignored).
Small report artifacts go to `experiments/`:

- `summary.json` — every run's config, history, validation/test metrics, and
  **confusion matrices**.
- `results.csv` and `summary.md` — comparison tables, best run, and axes.
- `pretrain.json` — full MAE metrics.
- `figures/` — pretraining curves, test-F1 ranking, validation curves, axis
  effects, best confusion matrix, and the best run's five test segmentations.

## Repository layout

```text
00_download_data.py                           # download tiles + Goiás points
01_generate_chips.py                          # MAE + downstream chip generation
02_train_mae.py                               # two-stream MAE pretraining
03_train_downstream.py                        # LoRA fine-tuning + annual segmentation
04_run_experiments.py                         # full pretrain + hyperparameter suite
.env.example                                  # credential template (copy to .env)
data/                                         # gitignored, never committed
  tiles/                                      # Landsat ARD tiles (~12 GB)
  chips/
    selfsupervised/                           # MAE shards + index/stats
    downstream/                               # point-supervised shards + index/stats
  goias_tiles.txt                             # 46 tile IDs covering Goiás
  goias_pontos_validacao_pastagem_mapbiomas_col6.csv
output/                                       # per-run artifacts (gitignored)
experiments/                                  # aggregate metrics/figures (tracked)
main.py                                       # placeholder entrypoint
AGENTS.md                                     # notes for AI coding sessions
pyproject.toml                                # uv / Python 3.12 project
```

All scripts live in the repository root. The entire `data/` directory is
gitignored and is never uploaded. Generated `output/` artifacts (metrics,
checkpoints, figures) are also gitignored; aggregate experiment results in
`experiments/` are tracked.

## Setup

The project uses Python 3.12 managed by `uv`. `numpy`, `rasterio`,
`python-dotenv`, PyTorch, and matplotlib are installed. Data acquisition also
needs `rsync` and `ssh` on the machine. PyTorch was resolved with the default
CUDA build; on the 10 GB GPU machine, reinstall the wheel matching its
driver/CUDA version if necessary.

```bash
cp .env.example .env          # fill in the LAPIG credentials
uv run python 00_download_data.py
uv run python 01_generate_chips.py --help
uv run python 02_train_mae.py --help
uv run python 03_train_downstream.py --help
uv run python 04_run_experiments.py --help
uv run python main.py
```

## Project status

- [x] Download the 46 Landsat ARD tiles covering Goiás (2020).
- [x] Filter the MapBiomas validation points to Goiás (1,709 points).
- [x] Add `00_download_data.py` for reproducible data acquisition.
- [x] Document data, samples, and method in this README.
- [x] Generate pretraining and downstream chips.
- [x] Implement the two-stream MAE training script (CPU smoke-tested).
- [x] Implement the LoRA downstream fine-tuning script (CPU smoke-tested).
- [x] Implement the full pretrain + hyperparameter experiment runner (CPU smoke-tested).
- [ ] Run the full-size MAE pretraining (20 epochs).
- [ ] Run the 10 downstream experiments on the cloud.
- [ ] Evaluate against MapBiomas Collection 6 and run the training experiments.

## Data sources

- Landsat ARD imagery: LAPIG.
- Pasture reference labels: MapBiomas Collection 6 validation points.
- State boundary: IBGE.
