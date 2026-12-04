# AGENTS.md

University assignment: classify MapBiomas Collection 6 validation points in
Goiás as pasture / non-pasture from Landsat ARD imagery in 2020. Each sample is
a 5×5 centred chip `(7, 6, 5, 5)`; the model predicts the central pixel. The
model is deliberately simple; the main purpose is to compare training
hyperparameters for a presentation. A previous 224×224 MAE/segmentation
pipeline was removed.

## Data layout

**The entire `data/` directory and generated `output/` are gitignored and must
never be uploaded.**

- `data/tiles/` — 2020 Landsat ARD tiles for Goiás (~12 GB for 42 bimonthly
  files × 46 tiles).
- `data/chips/points/` — the current dataset (~1.8 MB):
  - `chips.npy` — `(N, 7, 6, 5, 5)` uint8.
  - `labels.npy` — `(N,)` uint8.
  - `index.csv` — sample id, class, tile, coordinates, offset.
  - `dropped.csv` — points dropped because the centre pixel is all NoData.
  - `stats.json` — per-band mean/std over valid pixels.
  - `metadata.json` — counts, shape, timings.
- `data/goias_tiles.txt` — the 46 tile IDs covering Goiás.
- `data/goias_pontos_validacao_pastagem_mapbiomas_col6.csv` — 1,709 MapBiomas
  validation points in Goiás. 21 have an all-NoData centre and are dropped,
  leaving 1,688 samples (437 pasture / 1,251 non-pasture).
- `output/` — per-run artifacts (gitignored).
- `experiments/` — aggregate `summary.json`, `results.csv`, `summary.md`, and
  `figures/` (tracked).

All scripts live in the repository root.

Tile grid: 1°×1°, labeled by **NE corner** (`048W_14S` spans 49–48°W and
14–15°S), 4004×4004 px at 0.00025° (~30 m), EPSG:4326. Files are
`<band>_glad.swa.ard2_{m|p50}_30m_s_<start>_<end>_go_epsg.4326_v1.tif` for the
bands blue/green/red/nir/swir1/swir2/thermal; `m` is the six bimonthly
composites. Pixels are **uint8 with NoData = 255**. Tiles come from the LAPIG
server (`~/storage/hd-bernard`); credentials live in `.env` (template in
`.env.example`) and must never be committed.

## Method summary

- Input: one 5×5 window per point, centred exactly on the label pixel.
- Channel order: `(band, time, height, width)`, 7 bands × 6 dates.
- Model: two small branches.
  - Spatial: 2D CNN on the Nov–Dec composite, 7×5×5 → global average pool → 32.
  - Temporal: 1D CNN over the six dates of the centre pixel, 6×7 → average
    over time → 32.
  - Concatenate 64 features → dropout → one linear logit. About 15k parameters.
- Loss: `BCEWithLogitsLoss` with `pos_weight = negatives / positives`.
- Split: whole tiles assigned to train/validation/test (~70/15/15) to avoid
  spatial leakage.
- Augmentation: random dihedral transforms (flips + 90° rotations), valid
  because the label is always the centre pixel.
- Evaluation: point-level accuracy, precision, recall, F1, balanced accuracy,
  AUC, and confusion matrix at a fixed 0.5 threshold.

## Assignment requirements that shape the code

- Compare training choices, with **at least two options for each** of:
  parameter initialization, learning rate, learning-rate schedule, momentum,
  optimizer (RMSProp or Adam), and regularization type.
- Experiments must measure each combination, so runs are configurable,
  comparable, and reproducible instead of hard-coded.
- Grading weights code documentation and didactic presentation heavily; keep
  code readable and documented.
- Final deliverable is a document with two links: the presentation video (max
  30 minutes) and the GitHub repo with the training/test code.

## Environment and commands

- Python 3.12 managed with `uv`; `numpy`, `rasterio`, `python-dotenv`, PyTorch,
  and matplotlib are installed.
- System Python is newer, so always go through `uv`: `uv run python ...`.
- Data acquisition: copy `.env.example` to `.env`, fill in the LAPIG
  credentials, then run `uv run python 00_download_data.py`.
- Chip generation: `uv run python 01_generate_chips.py` (CPU/IO bound). Flags:
  `--chip-size 5`, `--limit-samples N`, `--max-invalid-frac`, `--out`,
  `--overwrite`.
- Training: `uv run python 02_train_classifier.py`. Auto-selects CUDA or CPU
  and writes metrics, checkpoints, and figures to `output/classifier/`.
  Key flags: `--epochs`, `--batch-size`, `--lr`, `--optimizer`, `--momentum`,
  `--scheduler`, `--init`, `--dropout`, `--weight-decay`, `--augment`,
  `--patience`, `--device`, `--max-steps`.
- Experiments: `uv run python 03_run_experiments.py`. Eleven one-axis variants
  with the same split/seed; resumable via `output/experiments/state.json`.
  `--list`, `--dry-run`, `--only`, `--skip`, `--force`, `--smoke`, and
  `--summarize-only` are available. Aggregate reports go to `experiments/`.
- This machine has **no GPU** (16 CPU cores, 14 GB RAM). Keep the code
  device-agnostic and auto-select CUDA when available.
- No tests, linter, formatter, or CI are configured. Do not claim a
  `test`/`lint`/`typecheck` command exists until one is added.

## Current state

- `README.md` documents the data, 5×5 chips, two-branch model, training, and
  experiment suite.
- `00_download_data.py`, `01_generate_chips.py`, `02_train_classifier.py`, and
  `03_run_experiments.py` are the entrypoints.
- The 1,688-sample 5×5 dataset is generated.
- The full 11-run suite is complete; aggregate results are in `experiments/`.
- The final document/video is still pending.
- The repository has an initial baseline commit; commit new work coherently.
