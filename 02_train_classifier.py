#!/usr/bin/env python3
"""Train a simple spatial-temporal CNN for central-pixel pasture classification.

Each sample is one 5x5 chip with shape ``(7, 6, 5, 5)`` (band, bimonthly date,
row, column), centred on a MapBiomas validation point.  The model predicts a
single logit for the centre pixel, so this is binary classification rather than
segmentation.

Model
-----
Two very small branches, easy to draw on a slide:

* **Spatial branch** — a 2D CNN on the last composite of the year (Nov–Dec),
  all 7 bands and the full 5x5 window.
* **Temporal branch** — a 1D CNN over the six dates of the centre pixel's
  7-band series.

Each branch is globally pooled to 32 features, the features are concatenated,
and one linear layer predicts the class.  The model has about 15k parameters.

Everything required by the assignment is configurable: weight initialization,
learning rate, schedule, momentum, optimizer, weight decay, and dropout.
``03_run_experiments.py`` runs the comparison.

Example
-------
    uv run python 02_train_classifier.py
    uv run python 02_train_classifier.py --epochs 2 --max-steps 3 --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BANDS = ("blue", "green", "red", "nir", "swir1", "swir2", "thermal")
DATES = (
    "20200101_20200228",
    "20200301_20200430",
    "20200501_20200630",
    "20200701_20200831",
    "20200901_20201031",
    "20201101_20201231",
)
DATE_LABELS = ("Jan-Feb", "Mar-Apr", "May-Jun", "Jul-Aug", "Sep-Oct", "Nov-Dec")
NODATA = 255
POSITIVE_CLASS = "Pastagem Cultivada"
TEST_FRACTION = 0.15
VAL_FRACTION = 0.15


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but no CUDA device is available")
    return torch.device(name)


def peak_memory_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / 1e9
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(usage) / (1024.0 * 1024.0)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_data(
    data_dir: Path,
) -> tuple[list[dict], np.ndarray, dict[str, Any]]:
    """Load the chip index, labels, and normalization statistics."""
    index_path = data_dir / "index.csv"
    if not index_path.is_file():
        raise SystemExit(f"missing {index_path}; run 01_generate_chips.py")
    with open(index_path, newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    if not records:
        raise SystemExit(f"{index_path} is empty")

    for name in ("chips.npy", "labels.npy", "stats.json"):
        if not (data_dir / name).is_file():
            raise SystemExit(f"missing {data_dir / name}; run 01_generate_chips.py")

    labels = np.load(data_dir / "labels.npy")
    stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))
    if labels.size != len(records):
        raise SystemExit(
            f"labels.npy has {labels.size} entries but index.csv has {len(records)}"
        )
    if list(stats.get("bands", [])) != list(BANDS):
        raise SystemExit(f"unexpected bands in stats.json: {stats.get('bands')}")

    chip_size = int(stats["chip_size"])
    band_mean = [float(stats["band_stats"][band]["mean"]) for band in BANDS]
    band_std = [float(stats["band_stats"][band]["std"]) for band in BANDS]
    data_config = {
        "bands": list(BANDS),
        "dates": list(DATES),
        "date_labels": list(DATE_LABELS),
        "chip_size": chip_size,
        "label_pixel": [chip_size // 2, chip_size // 2],
        "positive_class": POSITIVE_CLASS,
        "nodata": NODATA,
        "band_mean": band_mean,
        "band_std": band_std,
        "normalization": "x/255 then per-band mean/std; NoData -> 0",
    }
    return records, labels, data_config


class ChipDataset(Dataset):
    """Return normalized chips, binary labels, and record indices."""

    def __init__(
        self,
        data_dir: Path,
        records: list[dict],
        indices: np.ndarray,
        band_mean: list[float],
        band_std: list[float],
        augment: bool = False,
    ) -> None:
        self.records = records
        self.indices = np.asarray(indices, dtype=np.int64)
        self.chips = np.load(data_dir / "chips.npy", mmap_mode="r")
        self.labels = np.load(data_dir / "labels.npy", mmap_mode="r")
        self.augment = augment
        self.mean = (np.asarray(band_mean, dtype=np.float32) / 255.0).reshape(
            7, 1, 1, 1
        )
        self.std = np.maximum(
            np.asarray(band_std, dtype=np.float32) / 255.0, 1e-6
        ).reshape(7, 1, 1, 1)

    def __len__(self) -> int:
        return int(self.indices.size)

    def _dihedral(self, image: np.ndarray) -> np.ndarray:
        """Random rotation/flip shared by all bands and dates.

        Valid because the labelled point is always the centre pixel.
        """
        rotations = int(np.random.randint(0, 4))
        if rotations:
            image = np.rot90(image, rotations, axes=(2, 3))
        if np.random.rand() < 0.5:
            image = image[:, :, ::-1, :]
        if np.random.rand() < 0.5:
            image = image[:, :, :, ::-1]
        return np.ascontiguousarray(image)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int, int]:
        record_index = int(self.indices[position])
        record = self.records[record_index]
        offset = int(record["offset"])
        raw = np.asarray(self.chips[offset], dtype=np.uint8)
        valid = raw != NODATA
        image = raw.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image[~valid] = 0.0
        np.clip(image, -8.0, 8.0, out=image)
        if self.augment:
            image = self._dihedral(image)
        label = int(self.labels[offset])
        return torch.from_numpy(image), label, record_index


# ---------------------------------------------------------------------------
# Tile-level split
# ---------------------------------------------------------------------------


def _best_prefix(
    order: list[str],
    counts: dict[str, int],
    pasture: dict[str, int],
    target: float,
    min_tiles: int,
) -> tuple[list[str], int, int]:
    best: tuple[float, list[str], int, int] | None = None
    total = 0
    positives = 0
    for position, tile in enumerate(order):
        total += counts[tile]
        positives += pasture[tile]
        if position + 1 < min_tiles:
            continue
        score = abs(total - target)
        if best is None or score < best[0]:
            best = (score, order[: position + 1], total, positives)
    if best is None:
        return order, sum(counts[t] for t in order), sum(pasture[t] for t in order)
    return best[1], best[2], best[3]


def build_tile_split(records: list[dict], seed: int) -> dict[str, Any]:
    """Assign whole tiles to train/validation/test, roughly class-balanced."""
    tile_samples: dict[str, dict[int, int]] = defaultdict(dict)
    for record in records:
        tile_samples[record["tile"]][int(record["sample_id"])] = int(
            record["label"]
        )

    tiles = sorted(tile_samples)
    counts = {tile: len(tile_samples[tile]) for tile in tiles}
    pasture = {tile: sum(tile_samples[tile].values()) for tile in tiles}
    total = sum(counts.values())
    total_positives = sum(pasture.values())
    positive_rate = total_positives / max(1, total)
    target_test = TEST_FRACTION * total
    target_val = VAL_FRACTION * total
    if len(tiles) < 3:
        raise SystemExit(
            f"need at least 3 distinct tiles for a train/val/test split, got {len(tiles)}"
        )
    min_tiles = max(1, min(3, len(tiles) // 3))

    rng = random.Random(seed)
    best: tuple[float, list[str], list[str], list[str]] | None = None
    for _ in range(20000):
        order = tiles[:]
        rng.shuffle(order)
        test, test_n, test_p = _best_prefix(
            order, counts, pasture, target_test, min_tiles
        )
        test_set = set(test)
        remaining = [tile for tile in order if tile not in test_set]
        rng.shuffle(remaining)
        val, val_n, val_p = _best_prefix(
            remaining, counts, pasture, target_val, min_tiles
        )
        val_set = set(val)
        train = [tile for tile in remaining if tile not in val_set]
        if not train:
            continue
        train_n = total - test_n - val_n
        train_p = total_positives - test_p - val_p
        size_error = (
            abs(test_n / target_test - 1.0)
            + abs(val_n / target_val - 1.0)
            + abs(train_n / (total - target_test - target_val) - 1.0)
        )
        class_error = (
            abs(test_p / max(1, test_n) - positive_rate)
            + abs(val_p / max(1, val_n) - positive_rate)
            + abs(train_p / max(1, train_n) - positive_rate)
        )
        score = size_error + 2.0 * class_error
        if best is None or score < best[0]:
            best = (score, test, val, train)

    assert best is not None
    _, test_tiles, val_tiles, train_tiles = best
    split = {
        "seed": seed,
        "fractions": {
            "train": 1.0 - TEST_FRACTION - VAL_FRACTION,
            "val": VAL_FRACTION,
            "test": TEST_FRACTION,
        },
        "tiles": {
            "train": sorted(train_tiles),
            "val": sorted(val_tiles),
            "test": sorted(test_tiles),
        },
        "counts": {},
        "pasture": {},
    }
    for name, tile_list in split["tiles"].items():
        split["counts"][name] = sum(counts[tile] for tile in tile_list)
        split["pasture"][name] = sum(pasture[tile] for tile in tile_list)
    return split


def build_indices(
    records: list[dict], split: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tile_to_split: dict[str, str] = {}
    for name in ("train", "val", "test"):
        for tile in split["tiles"][name]:
            if tile in tile_to_split:
                raise RuntimeError(f"tile {tile} appears in two splits")
            tile_to_split[tile] = name
    groups: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for index, record in enumerate(records):
        groups[tile_to_split[record["tile"]]].append(index)
    return tuple(  # type: ignore[return-value]
        np.asarray(groups[name], dtype=np.int64) for name in ("train", "val", "test")
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class SpatialTemporalCNN(nn.Module):
    """A small spatial 2D CNN plus a temporal 1D CNN for the centre pixel.

    Input:  ``(B, 7, 6, H, W)`` with ``H = W = 5``.
    Output: ``(B,)`` logits for the centre pixel.
    """

    def __init__(
        self,
        in_channels: int = len(BANDS),
        steps: int = len(DATES),
        width: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.steps = steps
        self.width = width

        # Spatial branch: last composite of the year (Nov-Dec), 5x5 window.
        self.spatial = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        # Temporal branch: the centre pixel's 7-band series over six dates.
        self.temporal = nn.Sequential(
            nn.Conv1d(in_channels, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Conv1d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(width * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected (B, {self.in_channels}, T, H, W), got {x.shape}")
        batch, channels, steps, height, width = x.shape

        # Last date: (B, C, H, W) -> 2D CNN -> one feature vector per chip.
        last_image = x[:, :, -1]
        spatial_features = self.spatial(last_image).mean(dim=(2, 3))

        # Centre pixel: (B, C, T) -> 1D CNN over the six dates, then average.
        centre = x[:, :, :, height // 2, width // 2]
        temporal_features = self.temporal(centre).mean(dim=2)

        features = torch.cat((spatial_features, temporal_features), dim=1)
        return self.head(self.dropout(features)).squeeze(1)


def build_model(data_config: dict[str, Any], args: argparse.Namespace) -> nn.Module:
    return SpatialTemporalCNN(
        in_channels=len(data_config["bands"]),
        steps=len(data_config["dates"]),
        width=args.width,
        dropout=args.dropout,
    )


def init_weights(model: nn.Module, mode: str) -> None:
    """Apply the requested initialization (default keeps PyTorch's scheme)."""
    if mode == "default":
        return
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Conv1d, nn.Linear)):
            if mode == "xavier":
                nn.init.xavier_uniform_(module.weight)
            elif mode == "kaiming":
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            else:  # pragma: no cover - argparse enforces the choices
                raise ValueError(mode)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def roc_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Rank-based ROC AUC (0.5 for a random classifier)."""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    positives = probabilities[labels == 1]
    negatives = probabilities[labels == 0]
    if positives.size == 0 or negatives.size == 0:
        return 0.0
    order = np.argsort(probabilities, kind="mergesort")
    sorted_values = probabilities[order]
    ranks = np.empty(probabilities.size, dtype=np.float64)
    i = 0
    while i < probabilities.size:
        j = i
        while j + 1 < probabilities.size and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    n_pos = positives.size
    n_neg = negatives.size
    rank_sum = float(ranks[labels == 1].sum())
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)
    tp = int(((predictions == 1) & (labels == 1)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    support = int(labels.size)
    accuracy = (tp + tn) / support if support else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "support": support,
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float(0.5 * (recall + specificity)),
        "auc": float(roc_auc(labels, probabilities)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    max_steps: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[int], float]:
    model.eval()
    probabilities: list[float] = []
    labels: list[int] = []
    indices: list[int] = []
    loss_sum = 0.0
    count = 0
    for step, (x, y, index) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += float(criterion(logits, y.float())) * int(x.shape[0])
        count += int(x.shape[0])
        probabilities.extend(torch.sigmoid(logits).cpu().tolist())
        labels.extend(y.cpu().tolist())
        indices.extend(int(i) for i in index)
        if max_steps > 0 and step + 1 >= max_steps:
            break
    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(probabilities, dtype=np.float64),
        indices,
        loss_sum / max(1, count),
    )


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------


def plot_training_curves(history: list[dict[str, Any]], path: Path) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_f1"] for row in history], color="tab:green")
    axes[1].set_title("Validation F1")
    axes[1].set_xlabel("epoch")
    axes[2].plot(epochs, [row["val_balanced_accuracy"] for row in history], label="bal. acc.")
    axes[2].plot(epochs, [row["val_auc"] for row in history], label="AUC")
    axes[2].set_title("Validation metrics")
    axes[2].set_xlabel("epoch")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(metrics: dict[str, Any], path: Path, title: str) -> None:
    matrix = np.array(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=int
    )
    fig, axis = plt.subplots(figsize=(4.6, 4.2))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for col in range(2):
            axis.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                fontsize=14,
                color="white" if matrix[row, col] > matrix.max() / 2 else "black",
            )
    axis.set_xticks([0, 1], ["pred non-pasture", "pred pasture"])
    axis.set_yticks([0, 1], ["true non-pasture", "true pasture"])
    axis.set_title(
        f"{title}\nacc={metrics['accuracy']:.3f} F1={metrics['f1']:.3f} "
        f"bal={metrics['balanced_accuracy']:.3f}",
        fontsize=10,
    )
    fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc(labels: np.ndarray, probabilities: np.ndarray, path: Path) -> None:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    thresholds = np.unique(probabilities)[::-1]
    tpr: list[float] = [0.0]
    fpr: list[float] = [0.0]
    n_pos = max(1, int((labels == 1).sum()))
    n_neg = max(1, int((labels == 0).sum()))
    for threshold in thresholds:
        prediction = probabilities >= threshold
        tp = int((prediction & (labels == 1)).sum())
        fp = int((prediction & (labels == 0)).sum())
        tpr.append(tp / n_pos)
        fpr.append(fp / n_neg)
    fig, axis = plt.subplots(figsize=(4.8, 4.2))
    axis.plot(fpr, tpr, color="tab:blue")
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    axis.set_xlabel("false positive rate")
    axis.set_ylabel("true positive rate")
    axis.set_title(f"ROC (AUC={roc_auc(labels, probabilities):.3f})")
    axis.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_examples(
    data_dir: Path,
    records: list[dict],
    test_indices: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    count: int,
    seed: int,
    path: Path,
) -> None:
    if count <= 0 or test_indices.size == 0:
        return
    chips = np.load(data_dir / "chips.npy", mmap_mode="r")
    rng = np.random.default_rng(seed + 1234)
    chosen = rng.choice(
        test_indices.size, size=min(count, test_indices.size), replace=False
    )
    columns = 4
    rows = int(math.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.0 * columns, 3.0 * rows))
    axes = np.atleast_2d(axes)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, position in zip(axes.ravel(), chosen):
        record = records[int(test_indices[int(position)])]
        raw = np.asarray(chips[int(record["offset"])], dtype=np.uint8)
        rgb = np.stack((raw[2, -1], raw[1, -1], raw[0, -1]), axis=-1)
        rgb = rgb.astype(np.float32) / 255.0
        # Raw reflectance is dark; stretch the 2-98 percentile range so the
        # 5x5 chip is visible in the figure.
        values = rgb.reshape(-1, 3)
        low, high = np.percentile(values, (2, 98))
        if high <= low:
            high = low + 1e-6
        rgb = np.clip((rgb - low) / (high - low), 0.0, 1.0)
        label = int(record["label"])
        probability = float(probabilities[int(position)])
        prediction = int(probability >= threshold)
        axis.imshow(rgb, interpolation="nearest")
        axis.scatter(
            [raw.shape[-1] // 2],
            [raw.shape[-2] // 2],
            s=80,
            facecolors="none",
            edgecolors="lime" if prediction == label else "red",
            linewidths=1.8,
        )
        axis.set_title(
            f"sample {record['sample_id']}\n"
            f"true={label} pred={prediction} p={probability:.3f}",
            fontsize=8,
        )
        axis.axis("on")
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("Held-out test chips (Nov-Dec RGB, centre = label pixel)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def scheduler_factor(epoch: int, args: argparse.Namespace) -> float:
    if args.scheduler == "none":
        return 1.0
    warmup = max(0, args.warmup_epochs)
    if epoch < warmup:
        return float(epoch + 1) / float(warmup)
    progress = (epoch - warmup) / max(1, args.epochs - warmup)
    if args.scheduler == "cosine":
        minimum = 0.01
        return minimum + 0.5 * (1.0 - minimum) * (
            1.0 + math.cos(math.pi * progress)
        )
    if args.scheduler == "step":
        return 0.1 ** int((epoch - warmup) // max(1, args.step_size))
    raise ValueError(args.scheduler)


def build_optimizer(
    model: nn.Module, args: argparse.Namespace
) -> torch.optim.Optimizer:
    parameters = list(model.parameters())
    if args.optimizer == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=args.lr,
            betas=(args.momentum, 0.999),
            weight_decay=args.weight_decay,
        )
    if args.optimizer == "adam":
        return torch.optim.Adam(
            parameters,
            lr=args.lr,
            betas=(args.momentum, 0.999),
            weight_decay=args.weight_decay,
        )
    if args.optimizer == "rmsprop":
        return torch.optim.RMSprop(
            parameters,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    raise ValueError(args.optimizer)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = args.amp == "on" or (args.amp == "auto" and device.type == "cuda")
    if args.amp == "on" and device.type != "cuda":
        print("[warn] AMP is only enabled on CUDA; running CPU in float32")
        use_amp = False
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    data_dir = Path(args.data_dir)
    records, labels, data_config = load_data(data_dir)
    split = build_tile_split(records, args.seed)
    train_indices, val_indices, test_indices = build_indices(records, split)

    out_dir = Path(args.out_dir)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "split.json", split)
    write_json(out_dir / "config.json", vars(args))
    np.save(out_dir / "train_indices.npy", train_indices)
    np.save(out_dir / "val_indices.npy", val_indices)
    np.save(out_dir / "test_indices.npy", test_indices)

    print(
        "[split] "
        + " | ".join(
            f"{name}={len(split['tiles'][name])} tiles/"
            f"{split['counts'][name]} samples/"
            f"{split['pasture'][name]} pasture"
            for name in ("train", "val", "test")
        )
    )

    model = build_model(data_config, args).to(device)
    init_weights(model, args.init)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"[model] SpatialTemporalCNN width={args.width} dropout={args.dropout} "
        f"parameters={total_parameters:,}"
    )

    train_dataset = ChipDataset(
        data_dir,
        records,
        train_indices,
        data_config["band_mean"],
        data_config["band_std"],
        augment=args.augment == "dihedral",
    )
    val_dataset = ChipDataset(
        data_dir,
        records,
        val_indices,
        data_config["band_mean"],
        data_config["band_std"],
    )
    test_dataset = ChipDataset(
        data_dir,
        records,
        test_indices,
        data_config["band_mean"],
        data_config["band_std"],
    )

    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "drop_last": False,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    def worker_init(worker_id: int) -> None:
        worker_seed = args.seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=train_generator,
        worker_init_fn=worker_init,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset, shuffle=False, worker_init_fn=worker_init, **loader_kwargs
    )
    test_loader = DataLoader(
        test_dataset, shuffle=False, worker_init_fn=worker_init, **loader_kwargs
    )

    train_labels = labels[train_indices]
    positives = int(train_labels.sum())
    negatives = int(train_labels.size - positives)
    pos_weight = args.pos_weight
    if pos_weight < 0:
        pos_weight = negatives / positives if positives and negatives else 1.0
    print(
        f"[loss] pos_weight={pos_weight:.4f} "
        f"(train: {positives} pasture / {negatives} non-pasture)"
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device, dtype=torch.float32)
    )

    optimizer = build_optimizer(model, args)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except TypeError:  # pragma: no cover - older PyTorch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    print(
        f"[optimizer] {args.optimizer} lr={args.lr} momentum/beta1={args.momentum} "
        f"wd={args.weight_decay} scheduler={args.scheduler} init={args.init} "
        f"dropout={args.dropout} augment={args.augment}"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    metrics_path = out_dir / "metrics.csv"
    fields = [
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_balanced_accuracy",
        "val_auc",
    ]
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    patience = 0
    with open(metrics_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()

        for epoch in range(args.epochs):
            factor = scheduler_factor(epoch, args)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * factor

            model.train()
            running_loss = 0.0
            running_steps = 0
            optimizer.zero_grad(set_to_none=True)
            for step, (x, y, _index) in enumerate(train_loader):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    logits = model(x)
                    loss = criterion(logits, y.float())
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                running_loss += float(loss.detach())
                running_steps += 1
                if args.log_every > 0 and (step + 1) % args.log_every == 0:
                    print(
                        f"[train] epoch {epoch + 1}/{args.epochs} "
                        f"step {step + 1}/{len(train_loader)} "
                        f"loss={float(loss.detach()):.5f} lr={args.lr * factor:.2e}",
                        flush=True,
                    )
                if args.max_steps > 0 and step + 1 >= args.max_steps:
                    break

            train_loss = running_loss / max(1, running_steps)
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "best_loss": best_loss,
                "best_epoch": best_epoch,
                "model_config": {
                    "architecture": "SpatialTemporalCNN",
                    "in_channels": len(data_config["bands"]),
                    "steps": len(data_config["dates"]),
                    "width": args.width,
                    "dropout": args.dropout,
                    "spatial_input": "last date (Nov-Dec), 5x5, all bands",
                    "temporal_input": "centre pixel, 6 dates, all bands",
                },
                "data_config": data_config,
                "config": vars(args),
            }
            torch.save(payload, out_dir / "last.pt")

            val_labels, val_probabilities, _, val_loss = evaluate(
                model, val_loader, device, criterion, args.max_eval_steps
            )
            val_metrics = binary_metrics(val_labels, val_probabilities)
            row = {
                "epoch": epoch + 1,
                "lr": args.lr * factor,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_auc": val_metrics["auc"],
            }
            writer.writerow(row)
            handle.flush()
            history.append(row)

            improved = val_metrics["f1"] > best_f1 or (
                math.isclose(val_metrics["f1"], best_f1) and val_loss < best_loss
            )
            if improved:
                best_f1 = float(val_metrics["f1"])
                best_loss = float(val_loss)
                best_epoch = epoch + 1
                payload["best_f1"] = best_f1
                payload["best_loss"] = best_loss
                payload["best_epoch"] = best_epoch
                torch.save(payload, out_dir / "best.pt")
                patience = 0
            else:
                patience += 1

            print(
                f"[epoch {epoch + 1}/{args.epochs}] "
                f"train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
                f"val_f1={val_metrics['f1']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"val_rec={val_metrics['recall']:.4f} val_auc={val_metrics['auc']:.4f} "
                f"lr={args.lr * factor:.2e}",
                flush=True,
            )
            if args.patience > 0 and patience >= args.patience:
                print(f"[early-stop] no improvement for {patience} epochs")
                break

    best_path = out_dir / "best.pt"
    if best_path.is_file():
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        print(f"[eval] loaded {best_path} (epoch {best_epoch})")

    val_labels, val_probabilities, _, val_loss = evaluate(
        model, val_loader, device, criterion, args.max_eval_steps
    )
    test_labels, test_probabilities, test_index_order, test_loss = evaluate(
        model, test_loader, device, criterion, args.max_eval_steps
    )
    val_summary = binary_metrics(val_labels, val_probabilities)
    test_summary = binary_metrics(test_labels, test_probabilities)

    print("\n[validation]")
    for name in ("accuracy", "precision", "recall", "f1", "balanced_accuracy", "auc"):
        print(f"  {name:18s} {val_summary[name]:.4f}")
    print("\n[test]")
    for name in ("accuracy", "precision", "recall", "f1", "balanced_accuracy", "auc"):
        print(f"  {name:18s} {test_summary[name]:.4f}")
    print(f"  support            {test_summary['support']}")

    predictions_path = out_dir / "test_predictions.csv"
    prediction_rows = []
    for position, record_index in enumerate(test_index_order):
        record = records[int(record_index)]
        probability = float(test_probabilities[position])
        label = int(test_labels[position])
        prediction = int(probability >= 0.5)
        prediction_rows.append(
            {
                "sample_id": record["sample_id"],
                "tile": record["tile"],
                "label": label,
                "probability": probability,
                "prediction": prediction,
                "correct": int(prediction == label),
            }
        )
    prediction_rows.sort(key=lambda item: int(item["sample_id"]))
    with open(predictions_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "tile",
                "label",
                "probability",
                "prediction",
                "correct",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    final_model_path = out_dir / "final_model.pt"
    final_payload = {
        "checkpoint_type": "point_classifier",
        "model": model.state_dict(),
        "model_config": {
            "architecture": "SpatialTemporalCNN",
            "in_channels": len(data_config["bands"]),
            "steps": len(data_config["dates"]),
            "width": args.width,
            "dropout": args.dropout,
            "spatial_input": "last date (Nov-Dec), 5x5, all bands",
            "temporal_input": "centre pixel, 6 dates, all bands",
        },
        "data_config": data_config,
        "config": vars(args),
        "split": split,
        "threshold": 0.5,
        "metrics": {"val": val_summary, "test": test_summary},
        "source": "02_train_classifier.py",
    }
    torch.save(final_payload, final_model_path)

    plot_training_curves(history, figures_dir / "training_curves.png")
    plot_confusion(
        test_summary, figures_dir / "confusion_matrix.png", "Test (threshold=0.5)"
    )
    plot_roc(test_labels, test_probabilities, figures_dir / "roc.png")
    plot_examples(
        data_dir,
        records,
        test_indices,
        test_probabilities,
        0.5,
        args.num_visuals,
        args.seed,
        figures_dir / "examples.png",
    )

    metrics = {
        "config": vars(args),
        "model_config": final_payload["model_config"],
        "data_config": data_config,
        "split": split,
        "parameters": total_parameters,
        "train_label_counts": {
            "pasture": positives,
            "non_pasture": negatives,
            "pos_weight": float(pos_weight),
        },
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "threshold": 0.5,
        "val": val_summary,
        "test": test_summary,
        "history": history,
        "checkpoints": {
            "best": str(best_path),
            "last": str(out_dir / "last.pt"),
            "final_model": str(final_model_path),
        },
        "figures": {
            "training_curves": str(figures_dir / "training_curves.png"),
            "confusion_matrix": str(figures_dir / "confusion_matrix.png"),
            "roc": str(figures_dir / "roc.png"),
            "examples": str(figures_dir / "examples.png"),
        },
        "peak_memory_gb": peak_memory_gb(device),
    }
    write_json(out_dir / "metrics.json", metrics)
    print(f"\n[test predictions] {predictions_path}")
    print(f"[final model] {final_model_path}")
    print(f"[metrics] {out_dir / 'metrics.json'}")
    print(f"[figures] {figures_dir}")
    print(f"[peak memory] {metrics['peak_memory_gb']:.2f} GB")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a simple two-branch spatial-temporal CNN that classifies the "
            "centre pixel of a 5x5 multi-date Landsat chip."
        )
    )
    parser.add_argument("--data-dir", default="data/chips/points")
    parser.add_argument("--out-dir", default="output/classifier")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--optimizer", choices=("adamw", "adam", "rmsprop"), default="adamw"
    )
    parser.add_argument(
        "--momentum", type=float, default=0.9, help="Adam beta1 or RMSProp momentum"
    )
    parser.add_argument(
        "--scheduler", choices=("cosine", "step", "none"), default="cosine"
    )
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--step-size", type=int, default=10)
    parser.add_argument(
        "--init", choices=("default", "xavier", "kaiming"), default="default"
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--augment", choices=("dihedral", "none"), default="dihedral")
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=-1.0,
        help="BCE positive-class weight; negative means negatives/positives",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--amp", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-eval-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--num-visuals", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
