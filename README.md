# Pasture Classification in Goiás with a Simple Spatial-Temporal CNN

Binary classification of MapBiomas Collection 6 validation points in Goiás,
Brazil, from Landsat ARD imagery. Each sample is a **5×5 pixel chip** with six
bimonthly 2020 composites and seven bands; the model predicts whether the
**central pixel** is pasture (`Pastagem Cultivada`) or not.

The model is deliberately small: a 2D CNN on the last composite of the year
(spatial context) plus a 1D CNN over time for the centre pixel's own 7-band
series. It has about 15k parameters and trains in seconds on a CPU, so the
focus of the project is the comparison of training hyperparameters rather than
maximising accuracy.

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
July–August, September–October, and November–December. Each pixel therefore has
a `(6 time steps × 7 bands)` series.

Files follow the pattern

```text
<band>_glad.swa.ard2_m_30m_s_<start>_<end>_go_epsg.4326_v1.tif
```

The pipeline uses the 42 bimonthly files per tile (7 bands × 6 composites).
Tiles are stored under `data/tiles/<tile_id>/`; the entire `data/` directory is
gitignored (~12 GB). They were obtained from the LAPIG archive.

### Samples and labels

The samples are the MapBiomas Collection 6 pasture validation points. The
Brazil-wide file contains 136,913 points; after filtering to Goiás, 1,709
points remain.

| Class (`class_2020`) | Points |
|---|---|
| Pastagem Cultivada | 437 |
| Não Pastagem | 1,272 |
| **Total** | **1,709** |

Twenty-one points have NoData (255) at the label pixel in every band and date.
They are dropped during chip generation, leaving **1,688 samples** (437 pasture
/ 1,251 non-pasture). Pasture is only ~26% of the samples, so training uses a
positive-class weight and evaluation reports F1 and balanced accuracy.

### Chips

`01_generate_chips.py` writes **one 5×5 chip per validation point**:

- Shape `(N, 7, 6, 5, 5)` = (sample, band, date, row, column), uint8.
- The labelled point is exactly the **centre pixel** `[2, 2]`.
- The window is read from the tile mosaic, so points near tile borders use
  neighbouring tiles.
- Points whose centre pixel is NoData in all bands/dates are dropped. NoData
  inside a retained window is masked to zero after normalization.
- Total size is about 1.8 MB for all 1,688 samples.

Because every chip is centred on its label, random flips and 90° rotations are
valid augmentations.

## Method

### Model

```text
input (B, 7, 6, 5, 5)
├─ spatial branch: Nov–Dec composite, all 7 bands, 5×5
│    Conv2d(7→32, 3×3) + BN + ReLU
│    Conv2d(32→32, 3×3) + BN + ReLU
│    global average pool                         → 32 features
└─ temporal branch: centre pixel, 7 bands × 6 dates
     Conv1d(7→32, 3) + BN + ReLU
     Conv1d(32→32, 3) + BN + ReLU
     average over the six dates                 → 32 features

concatenate 64 features → Dropout → Linear(64→1)   # centre-pixel logit
```

The spatial branch uses the last composite of 2020 as a representative
snapshot; the temporal branch explicitly models the centre pixel's seasonal
trajectory.

### Training

- **Split:** whole tiles are assigned to train/validation/test (~70/15/15).
  Every point of a tile stays in one split, preventing spatial leakage.
- **Loss:** `BCEWithLogitsLoss` with `pos_weight = negatives / positives`.
- **Augmentation:** random dihedral transforms (8 combinations of rotations and
  flips) shared across all bands and dates.
- **Early stopping:** best validation F1, with a configurable patience.
- **Decision threshold:** fixed at 0.5.

All assignment axes are configurable from the command line: parameter
initialization, learning rate, schedule, momentum, optimizer, weight decay,
and dropout.

### Evaluation

Point-level accuracy, precision, recall, specificity, F1, balanced accuracy,
AUC, and the confusion matrix. The test labels are never used for model
selection.

## Chip generation

```bash
# All Goiás points → data/chips/points/
uv run python 01_generate_chips.py

# Smoke test on 20 points
uv run python 01_generate_chips.py --limit-samples 20 --out /tmp/chips_smoke

# Regenerate
uv run python 01_generate_chips.py --overwrite
```

Useful flags: `--chip-size 5`, `--max-invalid-frac 1.0`, `--limit-samples N`,
`--out`, `--overwrite`. The generator requires at least 3 distinct tiles.

Outputs:

```text
data/chips/points/
  chips.npy      # (N, 7, 6, 5, 5) uint8, memory-mappable
  labels.npy     # (N,) uint8, 0/1
  index.csv      # sample_id, class, label, tile, lat/long, offset
  dropped.csv    # points with a NoData centre pixel
  stats.json     # per-band mean/std over valid pixels
  metadata.json  # counts, shape, timings
```

## Training a model

```bash
uv run python 02_train_classifier.py
```

Defaults: 40 epochs, batch 128, AdamW at 1e-3 with cosine decay, weight decay
0.01, dropout 0.1, dihedral augmentation, early stopping after 10 epochs
without improvement. The script auto-selects CUDA and falls back to CPU.

Outputs under `output/classifier/`:

- `metrics.csv` — per-epoch training/validation history.
- `metrics.json` — config, split, parameter count, validation/test metrics.
- `config.json`, `split.json`, and the train/validation/test index arrays.
- `best.pt`, `last.pt`, `final_model.pt` — the final model includes
  `model_config`, `data_config`, split, and metrics.
- `test_predictions.csv` — sample-level probabilities and predictions.
- `figures/` — training curves, confusion matrix, ROC curve, and example chips.

Loading the exported model:

```python
import torch

checkpoint = torch.load(
    "output/classifier/final_model.pt", map_location="cpu", weights_only=False
)
model_config = checkpoint["model_config"]
data_config = checkpoint["data_config"]   # bands, dates, mean/std
```

## Hyperparameter experiments

`03_run_experiments.py` trains one variant per choice with the same data,
split, architecture, and seed, then aggregates the results:

| Axis | Variants |
|---|---|
| initialization | default, Xavier, Kaiming |
| learning rate | 1e-3, 1e-4 |
| LR schedule | cosine, step, none |
| momentum | 0.9, 0.99 (Adam β1 / RMSProp momentum) |
| optimizer | AdamW, Adam, RMSProp |
| regularization | weight decay 0.01/0.1, dropout 0.1/0.2 |

```bash
uv run python 03_run_experiments.py --list
uv run python 03_run_experiments.py --dry-run
uv run python 03_run_experiments.py --smoke --only baseline

# Full suite (11 runs)
uv run python 03_run_experiments.py
```

Runs are resumable through `output/experiments/state.json`; completed runs are
skipped and interrupted runs restart from scratch. Per-run artifacts stay in
gitignored `output/experiments/<run>/`. Tracked reports go to `experiments/`:

- `summary.json` — every run's config, history, metrics, confusion matrix.
- `results.csv` and `summary.md` — comparison tables and axis variants.
- `figures/` — test-F1 ranking, validation curves, axis effects, best
  confusion matrix, and the best run's example chips and curves.

## Results

The full suite (11 runs, seed 42, 40 epochs) is stored in `experiments/`. The
best run used a constant learning rate (`sched_none`): test F1 0.491, balanced
accuracy 0.655, AUC 0.705. The baseline reached F1 0.480.

| Axis | Variants (test F1) |
|---|---|
| initialization | default 0.480, Xavier 0.473, Kaiming 0.465 |
| learning rate | 1e-3 0.480, 1e-4 0.441 |
| schedule | none 0.491, cosine 0.480, step 0.463 |
| momentum | 0.9 0.480, 0.99 0.398 |
| optimizer | AdamW 0.480, RMSProp 0.476, Adam 0.474 |
| regularization | weight decay 0.1 0.486, dropout 0.2 0.483, baseline 0.480 |

The held-out test set has only 255 points (65 pasture), so differences of a
few hundredths are within noise. The comparison shows how the choices affect a
small model; it is not intended as a performance benchmark.

## Repository layout

```text
00_download_data.py        # download tiles + Goiás points
01_generate_chips.py       # 5x5 chips centred on each point
02_train_classifier.py     # two-branch spatial-temporal CNN
03_run_experiments.py      # hyperparameter comparison suite
main.py                    # prints the pipeline summary
.env.example               # credential template (copy to .env)
data/                      # gitignored, never committed
  tiles/                   # Landsat ARD tiles (~12 GB)
  chips/points/            # 5x5 chips (~1.8 MB)
  goias_tiles.txt
  goias_pontos_validacao_pastagem_mapbiomas_col6.csv
output/                    # per-run artifacts (gitignored)
experiments/               # aggregate metrics/figures (tracked)
AGENTS.md                  # notes for AI coding sessions
pyproject.toml             # uv / Python 3.12 project
```

## Setup

The project uses Python 3.12 managed with `uv`. `numpy`, `rasterio`,
`python-dotenv`, PyTorch, and matplotlib are installed. Data acquisition also
needs `rsync` and `ssh`.

```bash
cp .env.example .env          # fill in the LAPIG credentials
uv run python 00_download_data.py
uv run python 01_generate_chips.py
uv run python 02_train_classifier.py --help
uv run python 03_run_experiments.py --help
uv run python main.py
```

## Data sources

- Landsat ARD imagery: LAPIG.
- Pasture reference labels: MapBiomas Collection 6 validation points.
- State boundary: IBGE.
