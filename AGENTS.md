# AGENTS.md

University assignment: train and evaluate a neural network for **pasture
classification** in Goiás. Labels are MapBiomas Collection 6 validation points;
inputs are Landsat ARD bimonthly tiles for 2020. Data preparation and chip
generation exist; the model and training code do not yet.

## Data layout

**The entire `data/` directory and generated `output/` are gitignored and must
never be uploaded.**

- `data/tiles/` — 2020 Landsat ARD tiles for Goiás (~12 GB for the 42
  bimonthly files; optional `p50` adds ~1.7 GB).
- `data/chips/selfsupervised/` — MAE pretraining chips (~55.6 GB after the full
  run).
- `data/chips/downstream/` — point-supervised chips (~14 GB).
- `data/goias_tiles.txt` — the 46 tile IDs that cover Goiás.
- `data/goias_pontos_validacao_pastagem_mapbiomas_col6.csv` — 1,709
  validation points in Goiás, downloaded and filtered from the Brazil-wide
  MapBiomas CSV by `00_download_data.py` (only the Goiás file is kept). The
  filter uses `uf == "GO"`, the authoritative state label; a full-resolution
  IBGE boundary check agreed to within 50 m. 21 points are NoData at the label
  pixel in every band/date and are dropped for downstream training → 1,688
  samples (437 pasture / 1,251 non-pasture).
- `output/` — per-run artifacts (gitignored).
- `experiments/` — aggregate `summary.json`, `results.csv`, `summary.md`,
  `pretrain.json`, and figures (tracked).

All scripts live in the repository root.

Tile grid: 1°×1°, labeled by **NE corner** (`048W_14S` spans 49–48°W and
14–15°S), 4004×4004 px at 0.00025° (~30 m), EPSG:4326. Files are
`<band>_glad.swa.ard2_{m|p50}_30m_s_<start>_<end>_go_epsg.4326_v1.tif` for the
bands blue/green/red/nir/swir1/swir2/thermal; `m` is the six bimonthly
composites, `p50` an annual 2020 composite. Only 2020 files are local; the
server archive has every year, so filter by date when syncing. Pixels are
**uint8 with NoData = 255**; `_p50_` is not used by the chips.

Bimonthly data means several time steps per location, so loaders and models
must handle a temporal dimension rather than a single image. Tiles come from
the LAPIG server (`~/storage/hd-bernard`); credentials live in `.env` (template
in `.env.example`) and must never be committed.

## Method summary

- Inputs are 224×224 px chips over 6 bimonthly composites and 7 bands, stored as
  `(N, 7, 6, 224, 224)` uint8.
- Pretrain a **two-stream spatial-temporal 3D CNN MAE**: the spatial stream
  processes the six static frames, the temporal stream processes central frame
  differences, and their features are fused before a 3D convolutional decoder.
  Uses 16×16 patch tokens, learnable mask tokens, and random spatiotemporal
  masking.
- Fine-tune for segmentation with **point supervision**: the pretrained encoder
  is adapted with LoRA on its `Conv3d` layers, and a new annual decoder predicts
  the whole chip while the loss uses only the single labeled pixel. Four chips
  are generated per sample with the labeled pixel at a random position. Splits
  are by tile so all chips of a tile stay together.
- Final evaluation compares point predictions with MapBiomas Collection 6
  labels.

## Chip generation

One script contains both generators:

```bash
uv run python 01_generate_chips.py mae
uv run python 01_generate_chips.py downstream
```

- `mae` — stride 168 (25% overlap), all 46 tiles, skips chips with >50% NoData;
  26,404 chips (92 skipped for >50% NoData).
- `downstream` — four chips per sample with a uniformly random label position;
  6,752 chips from 1,688 samples.
- Smoke tests: `--limit-tiles 1`, `--limit-samples 20`. Use `--overwrite` to
  regenerate. Generation is CPU/IO-bound; it needs no GPU.
- Outputs are memory-mappable `.npy` shards opened with
  `np.load(..., mmap_mode="r")`, plus `index.csv` (shard offset and, downstream,
  `label_row`/`label_col`), `stats.json` (per-band mean/std), and per-tile
  `parts/` for resume. The whole `data/` directory is gitignored.

## Assignment requirements that shape the code

- Compare training choices, with **at least two options for each** of:
  parameter initialization, learning rate, learning-rate schedule, momentum,
  optimizer (RMSProp or Adam), and regularization type. Exhaustive search is
  not required.
- Experiments must measure the effect of each combination, so make runs
  configurable, comparable, and reproducible instead of hard-coding one
  training run.
- Grading weights code documentation and didactic presentation heavily; keep
  code readable and documented.
- Final deliverable is a document with two links: the presentation video
  (max 30 minutes) and the GitHub repo with the training/test code.

## Environment and commands

- Python 3.12 managed with `uv`; `numpy`, `rasterio`, `python-dotenv`, PyTorch,
  and matplotlib are installed.
- System Python is newer (3.14), so always go through `uv` to get the pinned
  interpreter: `uv run python ...`.
- Data acquisition: copy `.env.example` to `.env`, fill the LAPIG credentials,
  then run `uv run python 00_download_data.py`. It needs `rsync`/`ssh`, downloads
  only the 42 bimonthly `_m_` files per tile, and keeps only the Goiás points
  CSV. `.env` is gitignored; never commit real credentials.
- Chip generation: `uv run python 01_generate_chips.py {mae,downstream}`.
- MAE pretraining: `uv run python 02_train_mae.py --num-chips 0 --epochs 50`.
  `--num-chips 0` uses all chips; otherwise it selects a random subset with
  `--seed`. Auto-selects CUDA or CPU and writes metrics, checkpoints, and five
  visuals to `output/mae/`. Exports `final_model.pt` (full model plus
  `model_config`/`data_config`) and `encoder.pt` for downstream fine-tuning.
- Downstream fine-tuning:
  `uv run python 03_train_downstream.py --encoder output/mae/encoder.pt`.
  LoRA adapts the encoder `Conv3d` layers and a new annual decoder is trained
  from scratch. Splits are by tile (20% test, 70/30 train/val) and outputs go to
  `output/downstream/`, including five annual test-chip segmentation images.
- Full experiment suite:
  `uv run python 04_run_experiments.py --pretrain --mae-epochs 20 --max-minutes 120`.
  Stage 0 runs the full 26,404-chip MAE (resumable from `output/mae/last.pt`);
  stage 1 runs 10 downstream variants at 10 epochs × 200 steps with validation
  every 2 epochs. Incomplete downstream runs restart from scratch; completed
  runs are skipped. Aggregate metrics/confusion matrices/figures go to
  `experiments/`.
- This machine has **no GPU** (16 CPU cores, 14 GB RAM). Keep training code
  device-agnostic and auto-select CUDA when available.
- No tests, linter, formatter, or CI are configured. Do not claim a
  `test`/`lint`/`typecheck` command exists until you add one.

## Current state

- `README.md` documents the data, samples, chip format, and method.
- `00_download_data.py`, `01_generate_chips.py`, `02_train_mae.py`,
  `03_train_downstream.py`, and `04_run_experiments.py` are the current
  entrypoints. All are smoke-tested on CPU; full pretraining, the 10-run suite,
  and evaluation results are still pending.
- The repository has an initial baseline commit; commit new work coherently.
