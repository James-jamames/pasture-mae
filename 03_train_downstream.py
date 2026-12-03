#!/usr/bin/env python3
"""Downstream point-supervised pasture segmentation.

The pretrained two-stream MAE encoder is adapted with LoRA on every Conv3d,
and a new strong 3D convolutional decoder predicts an annual pasture map.  Only
the known sample pixel is supervised, so the loss is BCE at that pixel.

Tiles are never split across train/validation/test; all four chips of a sample
stay together.  At the end, five held-out test chips are rendered as annual
2020 segmentation overlays.

Example
-------
    uv run python 03_train_downstream.py \
        --encoder output/mae_cpu/encoder.pt \
        --epochs 30 --batch-size 8 --amp auto
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
import time
import warnings
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
CHIP_SIZE = 224
POSITIVE_CLASS = "Pastagem Cultivada"
TEST_FRACTION = 0.20
VAL_FRACTION_OF_REMAINDER = 0.30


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


# ---------------------------------------------------------------------------
# Pretrained encoder
# ---------------------------------------------------------------------------


class PatchEmbed3D(nn.Module):
    def __init__(self, in_channels: int, dim: int, patch: int) -> None:
        super().__init__()
        self.proj = nn.Conv3d(
            in_channels,
            dim,
            kernel_size=(1, patch, patch),
            stride=(1, patch, patch),
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class ConvBlock3D(nn.Module):
    def __init__(self, dim: int, kernel: tuple[int, int, int], dropout: float) -> None:
        super().__init__()
        groups = math.gcd(8, dim)
        padding = tuple(k // 2 for k in kernel)
        self.conv = nn.Conv3d(
            dim, dim, kernel_size=kernel, padding=padding, bias=False
        )
        self.norm = nn.GroupNorm(groups, dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.act(self.norm(self.conv(x))))


def temporal_difference(x: torch.Tensor) -> torch.Tensor:
    steps = x.shape[2]
    if steps == 1:
        return torch.zeros_like(x)
    out = torch.empty_like(x)
    out[:, :, 0] = x[:, :, 1] - x[:, :, 0]
    if steps > 2:
        out[:, :, 1:-1] = 0.5 * (x[:, :, 2:] - x[:, :, :-2])
    out[:, :, -1] = x[:, :, -1] - x[:, :, -2]
    return out


class TwoStreamEncoder(nn.Module):
    """Encoder mirror of the MAE checkpoint (mask tokens are loaded but unused)."""

    def __init__(
        self,
        in_channels: int,
        dim: int,
        patch: int,
        size: int,
        steps: int,
        spatial_depth: int,
        temporal_depth: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if size % patch != 0:
            raise ValueError("patch size must divide the chip size")
        self.patch = patch
        self.size = size
        self.steps = steps
        self.grid_h = size // patch
        self.grid_w = size // patch

        self.spatial_embed = PatchEmbed3D(in_channels, dim, patch)
        self.temporal_embed = PatchEmbed3D(in_channels, dim, patch)
        self.mask_token_spatial = nn.Parameter(torch.zeros(1, dim, 1, 1, 1))
        self.mask_token_temporal = nn.Parameter(torch.zeros(1, dim, 1, 1, 1))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, dim, steps, self.grid_h, self.grid_w)
        )
        self.spatial_encoder = nn.Sequential(
            *[ConvBlock3D(dim, (1, 3, 3), dropout) for _ in range(spatial_depth)]
        )
        self.temporal_encoder = nn.Sequential(
            *[ConvBlock3D(dim, (3, 3, 3), dropout) for _ in range(temporal_depth)]
        )
        self.fusion = nn.Sequential(
            nn.Conv3d(2 * dim, dim, kernel_size=1, bias=False),
            nn.GroupNorm(math.gcd(8, dim), dim),
            nn.GELU(),
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token_spatial, std=0.02)
        nn.init.trunc_normal_(self.mask_token_temporal, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1:] != (7, self.steps, self.size, self.size):
            raise ValueError(f"unexpected input shape {tuple(x.shape)}")
        differences = temporal_difference(x)
        spatial = self.spatial_embed(x)
        temporal = self.temporal_embed(differences)
        spatial = spatial + self.pos_embed
        temporal = temporal + self.pos_embed
        spatial = self.spatial_encoder(spatial)
        temporal = self.temporal_encoder(temporal)
        return self.fusion(torch.cat((spatial, temporal), dim=1))


class LoRAConv3d(nn.Module):
    """Low-rank adaptation of a frozen Conv3d kernel."""

    def __init__(self, conv: nn.Conv3d, rank: int, alpha: float) -> None:
        super().__init__()
        if conv.groups != 1:
            raise ValueError("LoRAConv3d only supports groups=1")
        self.conv = conv
        for parameter in self.conv.parameters():
            parameter.requires_grad = False
        out_channels = conv.weight.shape[0]
        kernel = conv.weight.shape[2] * conv.weight.shape[3] * conv.weight.shape[4]
        in_total = conv.weight.shape[1] * kernel
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, in_total))
        self.B = nn.Parameter(torch.zeros(out_channels, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = (self.B @ self.A).view_as(self.conv.weight) * self.scale
        weight = self.conv.weight + delta
        return F.conv3d(
            x,
            weight,
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )


def apply_lora(module: nn.Module, rank: int, alpha: float) -> None:
    if rank <= 0:
        return
    for name, child in list(module.named_children()):
        if isinstance(child, LoRAConv3d):
            continue
        if isinstance(child, nn.Conv3d):
            setattr(module, name, LoRAConv3d(child, rank, alpha))
        else:
            apply_lora(child, rank, alpha)


class AnnualDecoder(nn.Module):
    def __init__(
        self, dim: int, patch: int, depth: int, dropout: float
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[ConvBlock3D(dim, (3, 3, 3), dropout) for _ in range(depth)]
        )
        self.head = nn.ConvTranspose3d(
            dim,
            1,
            kernel_size=(1, patch, patch),
            stride=(1, patch, patch),
        )

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        features = self.blocks(fused)
        logits = self.head(features)  # (B, 1, T, 224, 224)
        return logits.mean(dim=2)  # annual map (B, 1, 224, 224)


class DownstreamModel(nn.Module):
    def __init__(self, encoder: TwoStreamEncoder, decoder: AnnualDecoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def load_encoder(
    path: Path, device: torch.device
) -> tuple[TwoStreamEncoder, dict, dict]:
    if not path.is_file():
        raise SystemExit(f"encoder checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if "encoder" not in checkpoint or "model_config" not in checkpoint:
        raise SystemExit(f"{path} is not a 02_train_mae.py encoder checkpoint")
    model_config = checkpoint["model_config"]
    data_config = checkpoint.get("data_config", {})
    if list(data_config.get("bands", [])) != list(BANDS):
        raise SystemExit(
            f"encoder bands {data_config.get('bands')} do not match {BANDS}"
        )
    if list(data_config.get("dates", [])) != list(DATES):
        raise SystemExit(
            f"encoder dates {data_config.get('dates')} do not match {DATES}"
        )

    encoder = TwoStreamEncoder(
        in_channels=model_config["in_channels"],
        dim=model_config["dim"],
        patch=model_config["patch_size"],
        size=model_config["size"],
        steps=model_config["steps"],
        spatial_depth=model_config["spatial_depth"],
        temporal_depth=model_config["temporal_depth"],
        dropout=model_config["dropout"],
    ).to(device)
    encoder.load_state_dict(checkpoint["encoder"], strict=True)
    print(f"[encoder] loaded {path}")
    return encoder, model_config, data_config


# ---------------------------------------------------------------------------
# Downstream chips
# ---------------------------------------------------------------------------


def load_records(data_dir: Path) -> list[dict]:
    index_path = data_dir / "index.csv"
    if not index_path.is_file():
        raise SystemExit(f"missing {index_path}; run 01_generate_chips.py downstream")
    with open(index_path, newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    if not records:
        raise SystemExit(f"{index_path} is empty")
    return records


class ChipDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        records: list[dict],
        indices: np.ndarray,
        band_mean: list[float],
        band_std: list[float],
        cache_size: int = 4,
    ) -> None:
        self.data_dir = data_dir
        self.records = records
        self.indices = np.asarray(indices, dtype=np.int64)
        self.cache_size = cache_size
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.mean01 = (np.asarray(band_mean, dtype=np.float32) / 255.0).reshape(
            7, 1, 1, 1
        )
        self.std01 = np.maximum(
            np.asarray(band_std, dtype=np.float32) / 255.0, 1e-6
        ).reshape(7, 1, 1, 1)

    def __len__(self) -> int:
        return len(self.indices)

    def _get_shard(self, relative: str) -> np.ndarray:
        if relative in self.cache:
            self.cache.move_to_end(relative)
            return self.cache[relative]
        path = self.data_dir / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        shard = np.load(path, mmap_mode="r")
        self.cache[relative] = shard
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return shard

    def fetch(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
        record = self.records[index]
        shard = self._get_shard(record["shard"])
        raw = np.array(shard[int(record["offset"])], dtype=np.uint8, copy=True)
        valid = raw != NODATA
        image = raw.astype(np.float32) / 255.0
        image = (image - self.mean01) / self.std01
        image[~valid] = 0.0
        label = 1 if record["class_2020"].strip() == POSITIVE_CLASS else 0
        return (
            torch.from_numpy(image),
            torch.from_numpy(valid),
            label,
            int(record["label_row"]),
            int(record["label_col"]),
            index,
        )

    def __getitem__(
        self, position: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
        return self.fetch(int(self.indices[position]))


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
    best: tuple[float, int, int, list[str]] | None = None
    total = 0
    positives = 0
    for position, tile in enumerate(order):
        total += counts[tile]
        positives += pasture[tile]
        if position + 1 < min_tiles:
            continue
        score = abs(total - target)
        if best is None or score < best[0]:
            best = (score, total, positives, order[: position + 1])
    if best is None:
        return order, sum(counts[t] for t in order), sum(pasture[t] for t in order)
    return best[3], best[1], best[2]


def build_tile_split(records: list[dict], seed: int) -> dict[str, Any]:
    tile_samples: dict[str, dict[int, int]] = defaultdict(dict)
    for record in records:
        tile = record["tile"]
        sample_id = int(record["sample_id"])
        label = 1 if record["class_2020"].strip() == POSITIVE_CLASS else 0
        tile_samples[tile][sample_id] = label

    tiles = sorted(tile_samples)
    counts = {tile: len(tile_samples[tile]) for tile in tiles}
    pasture = {tile: sum(tile_samples[tile].values()) for tile in tiles}
    total = sum(counts.values())
    total_positives = sum(pasture.values())
    target_test = TEST_FRACTION * total
    target_val = VAL_FRACTION_OF_REMAINDER * (1.0 - TEST_FRACTION) * total
    min_tiles = 5 if len(tiles) >= 15 else 2

    rng = random.Random(seed)
    best: tuple[float, list[str], list[str], list[str]] | None = None
    for _ in range(30000):
        order = tiles[:]
        rng.shuffle(order)
        test, test_n, test_p = _best_prefix(
            order, counts, pasture, target_test, min_tiles
        )
        remaining = [tile for tile in order if tile not in set(test)]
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
        error = (
            abs(test_n / target_test - 1.0)
            + abs(val_n / target_val - 1.0)
            + abs(train_n / (total - target_test - target_val) - 1.0)
        )
        class_error = (
            abs(test_p / max(1, test_n) - total_positives / total)
            + abs(val_p / max(1, val_n) - total_positives / total)
            + abs(train_p / max(1, train_n) - total_positives / total)
        )
        score = error + 2.0 * class_error
        if best is None or score < best[0]:
            best = (score, test, val, train)

    assert best is not None
    _, test_tiles, val_tiles, train_tiles = best
    split = {
        "seed": seed,
        "tiles": {
            "train": sorted(train_tiles),
            "val": sorted(val_tiles),
            "test": sorted(test_tiles),
        },
        "targets": {
            "train_fraction": 1.0 - TEST_FRACTION - VAL_FRACTION_OF_REMAINDER * (1.0 - TEST_FRACTION),
            "val_fraction": VAL_FRACTION_OF_REMAINDER * (1.0 - TEST_FRACTION),
            "test_fraction": TEST_FRACTION,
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
    tile_to_split = {}
    for name in ("train", "val", "test"):
        for tile in split["tiles"][name]:
            if tile in tile_to_split:
                raise RuntimeError(f"tile {tile} appears in two splits")
            tile_to_split[tile] = name
    groups: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for index, record in enumerate(records):
        groups[tile_to_split[record["tile"]]].append(index)
    return (
        np.asarray(groups["train"], dtype=np.int64),
        np.asarray(groups["val"], dtype=np.int64),
        np.asarray(groups["test"], dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def binary_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = (np.asarray(probabilities) >= threshold).astype(np.int64)
    tp = int(((predictions == 1) & (labels == 1)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    support = int(labels.size)
    accuracy = (tp + tn) / support if support else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "support": support,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": 0.5 * (recall + specificity),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    records: list[dict],
    device: torch.device,
    threshold: float,
    max_steps: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    probabilities: list[float] = []
    labels: list[int] = []
    indices: list[int] = []
    loss_sum = 0.0
    loss_count = 0

    for step, (x, _valid, y, rows, cols, index) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        rows = rows.to(device)
        cols = cols.to(device)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        point_logits = logits[torch.arange(x.shape[0], device=device), 0, rows, cols]
        loss_sum += float(
            F.binary_cross_entropy_with_logits(
                point_logits, y.float(), reduction="sum"
            )
        )
        loss_count += int(x.shape[0])
        probabilities.extend(torch.sigmoid(point_logits).cpu().tolist())
        labels.extend(y.cpu().tolist())
        indices.extend(index.cpu().tolist())
        if max_steps > 0 and step + 1 >= max_steps:
            break

    label_array = np.asarray(labels, dtype=np.int64)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    chip_metrics = binary_metrics(label_array, probability_array, threshold)

    sample_probabilities: dict[int, list[float]] = defaultdict(list)
    sample_labels: dict[int, int] = {}
    sample_tiles: dict[int, str] = {}
    for probability, label, index in zip(probabilities, labels, indices):
        record = records[index]
        sample_id = int(record["sample_id"])
        sample_probabilities[sample_id].append(float(probability))
        sample_labels[sample_id] = int(label)
        sample_tiles[sample_id] = record["tile"]

    sample_rows: list[dict[str, Any]] = []
    sample_y: list[int] = []
    sample_p: list[float] = []
    for sample_id in sorted(sample_probabilities):
        mean_probability = float(np.mean(sample_probabilities[sample_id]))
        label = sample_labels[sample_id]
        prediction = int(mean_probability >= threshold)
        sample_rows.append(
            {
                "sample_id": sample_id,
                "tile": sample_tiles[sample_id],
                "label": label,
                "probability": mean_probability,
                "prediction": prediction,
                "correct": int(prediction == label),
            }
        )
        sample_y.append(label)
        sample_p.append(mean_probability)

    sample_metrics = binary_metrics(
        np.asarray(sample_y, dtype=np.int64),
        np.asarray(sample_p, dtype=np.float64),
        threshold,
    )
    metrics = {
        "loss": loss_sum / max(1, loss_count),
        "threshold": threshold,
        "chip": chip_metrics,
        "sample": sample_metrics,
        "chips_evaluated": len(probabilities),
        "samples_evaluated": len(sample_rows),
    }
    return metrics, sample_rows


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------


def annual_rgb(
    image: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # image: (7, 6, H, W) normalized/denormalized 0-1
    rgb = np.stack((image[2], image[1], image[0]), axis=-1)  # (6,H,W,3)
    valid_rgb = valid[2] & valid[1] & valid[0]  # (6,H,W)
    rgb = rgb.copy()
    rgb[~valid_rgb] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        annual = np.nanmedian(rgb, axis=0)
    valid_annual = ~np.isnan(annual).all(axis=-1)
    annual = np.nan_to_num(annual, nan=0.0)
    values = annual[valid_annual]
    if values.size:
        low, high = np.percentile(values, (2, 98))
    else:
        low, high = 0.0, 1.0
    if high <= low:
        high = low + 1e-6
    annual = np.clip((annual - low) / (high - low), 0.0, 1.0)
    annual[~valid_annual] = 0.0
    return annual, valid_annual


def save_segmentation_visual(
    image: np.ndarray,
    valid: np.ndarray,
    probability: np.ndarray,
    label: int,
    row: int,
    col: int,
    sample_id: int,
    threshold: float,
    output_path: Path,
) -> None:
    annual, _ = annual_rgb(image, valid)
    mask = probability >= threshold
    overlay = annual.copy()
    overlay[mask] = overlay[mask] * 0.35 + np.array([0.0, 1.0, 0.0]) * 0.65

    point_probability = float(probability[row, col])
    point_prediction = int(point_probability >= threshold)
    true_name = "Pastagem" if label == 1 else "Não Pastagem"
    predicted_name = "Pastagem" if point_prediction == 1 else "Não Pastagem"

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(annual)
    axes[0].set_title("Annual 2020 composite", fontsize=10)
    axes[0].axis("off")
    axes[1].imshow(overlay)
    axes[1].set_title("Predicted annual pasture mask", fontsize=10)
    axes[1].scatter(
        [col],
        [row],
        s=70,
        facecolors="none",
        edgecolors="white" if label == 1 else "red",
        linewidths=1.6,
    )
    axes[1].axis("off")
    fig.suptitle(
        f"sample {sample_id} | true={true_name} | pred={predicted_name} "
        f"| p={point_probability:.3f} | threshold={threshold:.2f}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def generate_test_visuals(
    model: nn.Module,
    dataset: ChipDataset,
    test_indices: np.ndarray,
    records: list[dict],
    seed: int,
    threshold: float,
    count: int,
    output_dir: Path,
) -> list[Path]:
    if count <= 0:
        return []
    by_sample: dict[int, list[int]] = defaultdict(list)
    for index in test_indices:
        record = records[int(index)]
        by_sample[int(record["sample_id"])].append(int(index))
    sample_ids = sorted(by_sample)
    rng = np.random.default_rng(seed + 5000)
    chosen = rng.choice(
        sample_ids, size=min(count, len(sample_ids)), replace=False
    )
    model.eval()
    paths: list[Path] = []
    for sample_id in chosen:
        chip_index = int(rng.choice(by_sample[int(sample_id)]))
        x, valid, label, row, col, _ = dataset.fetch(chip_index)
        x = x.unsqueeze(0).to(next(model.parameters()).device)
        logits = model(x)
        probability = torch.sigmoid(logits[0, 0]).cpu().numpy()
        image = (
            x[0] * torch.as_tensor(dataset.std01, device=x.device, dtype=x.dtype)
            + torch.as_tensor(dataset.mean01, device=x.device, dtype=x.dtype)
        )
        image = image.clamp(0.0, 1.0).cpu().numpy()
        path = output_dir / f"sample_{int(sample_id)}.png"
        save_segmentation_visual(
            image,
            valid.cpu().numpy(),
            probability,
            label,
            row,
            col,
            int(sample_id),
            threshold,
            path,
        )
        paths.append(path)
        print(f"[visual] {path}")
    return paths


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


def init_decoder_weights(decoder: nn.Module, mode: str) -> None:
    if mode == "default":
        return
    for module in decoder.modules():
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
            if mode == "xavier":
                nn.init.xavier_uniform_(module.weight)
            elif mode == "kaiming":
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    use_amp = args.amp == "on" or (args.amp == "auto" and device.type == "cuda")
    if args.amp == "on" and device.type != "cuda":
        print("[warn] AMP is only enabled on CUDA; running CPU in float32")
        use_amp = False
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    encoder, model_config, data_config = load_encoder(
        Path(args.encoder), device
    )
    data_dir = Path(args.data_dir)
    records = load_records(data_dir)
    split = build_tile_split(records, args.seed)
    train_indices, val_indices, test_indices = build_indices(records, split)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir = out_dir / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "split.json").write_text(
        json.dumps(split, indent=2) + "\n", encoding="utf-8"
    )
    np.save(out_dir / "train_indices.npy", train_indices)
    np.save(out_dir / "val_indices.npy", val_indices)
    np.save(out_dir / "test_indices.npy", test_indices)
    (out_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2) + "\n", encoding="utf-8"
    )

    print(
        "[split] "
        + " | ".join(
            f"{name}={len(split['tiles'][name])} tiles/"
            f"{split['counts'][name]} samples/"
            f"{split['pasture'][name]} pasture"
            for name in ("train", "val", "test")
        )
    )
    train_tiles = set(split["tiles"]["train"])
    val_tiles = set(split["tiles"]["val"])
    test_tiles = set(split["tiles"]["test"])
    if train_tiles & val_tiles or train_tiles & test_tiles or val_tiles & test_tiles:
        raise RuntimeError("tile leakage between splits")

    # Freeze the base encoder, then attach LoRA adapters.
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    apply_lora(encoder, args.lora_rank, args.lora_alpha)
    decoder = AnnualDecoder(
        dim=model_config["dim"],
        patch=model_config["patch_size"],
        depth=args.decoder_depth,
        dropout=args.dropout,
    ).to(device)
    init_decoder_weights(decoder, args.init)
    model = DownstreamModel(encoder, decoder).to(device)

    lora_parameters = [
        parameter for parameter in encoder.parameters() if parameter.requires_grad
    ]
    decoder_parameters = list(decoder.parameters())
    trainable = sum(p.numel() for p in lora_parameters + decoder_parameters)
    total_parameters = sum(p.numel() for p in model.parameters())
    print(
        f"[model] trainable={trainable:,} / total={total_parameters:,} "
        f"(LoRA rank={args.lora_rank}, alpha={args.lora_alpha}, "
        f"decoder depth={args.decoder_depth})"
    )

    mean01 = np.asarray(data_config["band_mean"], dtype=np.float32)
    std01 = np.asarray(data_config["band_std"], dtype=np.float32)
    train_dataset = ChipDataset(data_dir, records, train_indices, mean01, std01)
    val_dataset = ChipDataset(data_dir, records, val_indices, mean01, std01)
    test_dataset = ChipDataset(data_dir, records, test_indices, mean01, std01)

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

    optimizer_groups: list[dict[str, Any]] = []
    if lora_parameters:
        optimizer_groups.append(
            {"params": lora_parameters, "lr": args.lora_lr, "base_lr": args.lora_lr}
        )
    optimizer_groups.append(
        {"params": decoder_parameters, "lr": args.lr, "base_lr": args.lr}
    )
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            optimizer_groups, weight_decay=args.weight_decay
        )
    elif args.optimizer == "adam":
        optimizer = torch.optim.Adam(
            optimizer_groups, weight_decay=args.weight_decay
        )
    elif args.optimizer == "rmsprop":
        optimizer = torch.optim.RMSprop(
            optimizer_groups,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    else:
        raise ValueError(args.optimizer)

    pos_weight_value = args.pos_weight
    if pos_weight_value < 0:
        positives = sum(
            1 for index in train_indices
            if records[int(index)]["class_2020"].strip() == POSITIVE_CLASS
        )
        negatives = len(train_indices) - positives
        pos_weight_value = negatives / positives if positives else 1.0
    print(f"[loss] pos_weight={pos_weight_value:.4f}")
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], device=device, dtype=torch.float32)
    )

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except TypeError:  # pragma: no cover - older PyTorch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 0
    best_f1 = -1.0
    best_loss = float("inf")
    if args.resume:
        checkpoint_path = Path(args.resume)
        if not checkpoint_path.is_file():
            raise SystemExit(f"resume checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_f1 = float(checkpoint.get("best_f1", best_f1))
        best_loss = float(checkpoint.get("best_loss", best_loss))
        print(f"[resume] {checkpoint_path} at epoch {start_epoch}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    csv_path = out_dir / "metrics.csv"
    fields = [
        "epoch",
        "lr_decoder",
        "lr_lora",
        "train_loss",
        "val_loss",
        "val_chip_accuracy",
        "val_chip_precision",
        "val_chip_recall",
        "val_chip_f1",
        "val_sample_accuracy",
        "val_sample_precision",
        "val_sample_recall",
        "val_sample_f1",
        "val_sample_balanced_accuracy",
    ]
    history: list[dict[str, Any]] = []
    patience = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()

        for epoch in range(start_epoch, args.epochs):
            epoch_started = time.time()
            factor = scheduler_factor(epoch, args)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            lr_decoder = args.lr * factor
            lr_lora = args.lora_lr * factor if lora_parameters else 0.0

            model.train()
            running_loss = 0.0
            running_steps = 0
            micro = 0
            optimizer.zero_grad(set_to_none=True)
            for step, (x, _valid, y, rows, cols, _index) in enumerate(train_loader):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                rows = rows.to(device)
                cols = cols.to(device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    logits = model(x)
                    point_logits = logits[
                        torch.arange(x.shape[0], device=device), 0, rows, cols
                    ]
                    loss = criterion(point_logits, y.float())

                scaler.scale(loss / args.grad_accum).backward()
                micro += 1
                if micro == args.grad_accum:
                    if args.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), args.grad_clip
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    micro = 0

                running_loss += float(loss.detach())
                running_steps += 1
                if args.log_every > 0 and (step + 1) % args.log_every == 0:
                    print(
                        f"[train] epoch {epoch + 1}/{args.epochs} "
                        f"step {step + 1}/{len(train_loader)} "
                        f"loss={float(loss.detach()):.5f} "
                        f"lr={lr_decoder:.2e}",
                        flush=True,
                    )
                if args.max_steps > 0 and step + 1 >= args.max_steps:
                    break

            if micro > 0:
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.grad_clip
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            train_loss = running_loss / max(1, running_steps)
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "best_loss": best_loss,
                "model_config": model_config,
                "data_config": data_config,
                "config": vars(args),
            }
            torch.save(payload, out_dir / "last.pt")

            should_validate = (
                (epoch + 1) % args.val_every == 0
                or epoch == args.epochs - 1
            )
            if not should_validate:
                print(
                    f"[epoch {epoch + 1}/{args.epochs}] "
                    f"train_loss={train_loss:.5f} "
                    f"validation skipped (every {args.val_every} epochs) "
                    f"lr={lr_decoder:.2e} time={time.time() - epoch_started:.1f}s",
                    flush=True,
                )
                continue

            val_metrics, _ = evaluate(
                model,
                val_loader,
                records,
                device,
                args.threshold,
                args.max_eval_steps,
            )
            val_chip = val_metrics["chip"]
            val_sample = val_metrics["sample"]
            row = {
                "epoch": epoch + 1,
                "lr_decoder": lr_decoder,
                "lr_lora": lr_lora,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_chip_accuracy": val_chip["accuracy"],
                "val_chip_precision": val_chip["precision"],
                "val_chip_recall": val_chip["recall"],
                "val_chip_f1": val_chip["f1"],
                "val_sample_accuracy": val_sample["accuracy"],
                "val_sample_precision": val_sample["precision"],
                "val_sample_recall": val_sample["recall"],
                "val_sample_f1": val_sample["f1"],
                "val_sample_balanced_accuracy": val_sample["balanced_accuracy"],
            }
            writer.writerow(row)
            handle.flush()
            history.append(row)

            improved = (
                val_sample["f1"] > best_f1
                or (
                    math.isclose(val_sample["f1"], best_f1)
                    and val_metrics["loss"] < best_loss
                )
            )
            if improved:
                best_f1 = val_sample["f1"]
                best_loss = val_metrics["loss"]
                payload["best_f1"] = best_f1
                payload["best_loss"] = best_loss
                torch.save(payload, out_dir / "best.pt")
                patience = 0
            else:
                patience += 1

            print(
                f"[epoch {epoch + 1}/{args.epochs}] "
                f"train_loss={train_loss:.5f} val_loss={val_metrics['loss']:.5f} "
                f"chip_f1={val_chip['f1']:.4f} sample_f1={val_sample['f1']:.4f} "
                f"sample_acc={val_sample['accuracy']:.4f} "
                f"sample_rec={val_sample['recall']:.4f} "
                f"lr={lr_decoder:.2e} time={time.time() - epoch_started:.1f}s",
                flush=True,
            )
            if args.patience > 0 and patience >= args.patience:
                print(f"[early-stop] no improvement for {patience} epochs")
                break

    best_path = out_dir / "best.pt"
    if best_path.is_file():
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        print(f"[eval] loaded {best_path}")

    final_val, _ = evaluate(
        model, val_loader, records, device, args.threshold, args.max_eval_steps
    )
    final_test, test_rows = evaluate(
        model, test_loader, records, device, args.threshold, args.max_eval_steps
    )

    print("\n[test] sample-level metrics")
    for name in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
    ):
        print(f"  {name:18s} {final_test['sample'][name]:.4f}")
    print(
        f"  support            {final_test['sample']['support']} samples "
        f"({final_test['samples_evaluated']} evaluated)"
    )
    print("[test] chip-level metrics")
    for name in ("accuracy", "precision", "recall", "f1", "balanced_accuracy"):
        print(f"  {name:18s} {final_test['chip'][name]:.4f}")

    predictions_path = out_dir / "test_predictions.csv"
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
        writer.writerows(test_rows)

    final_model_path = out_dir / "final_model.pt"
    torch.save(
        {
            "checkpoint_type": "downstream_segmentation",
            "model": model.state_dict(),
            "model_config": model_config,
            "data_config": data_config,
            "downstream_config": vars(args),
            "split": split,
            "metrics": {"val": final_val, "test": final_test},
            "source": "03_train_downstream.py",
        },
        final_model_path,
    )

    visual_paths = generate_test_visuals(
        model,
        test_dataset,
        test_indices,
        records,
        args.seed,
        args.threshold,
        args.num_visuals,
        visuals_dir,
    )

    metrics = {
        "config": vars(args),
        "model_config": model_config,
        "data_config": data_config,
        "split": split,
        "trainable_parameters": trainable,
        "total_parameters": total_parameters,
        "best_f1": best_f1,
        "best_loss": best_loss,
        "val": final_val,
        "test": final_test,
        "history": history,
        "visuals": [str(path) for path in visual_paths],
        "checkpoints": {
            "best": str(best_path),
            "last": str(out_dir / "last.pt"),
            "final_model": str(final_model_path),
        },
        "peak_memory_gb": peak_memory_gb(device),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[test predictions] {predictions_path}")
    print(f"[final model] {final_model_path}")
    print(f"[metrics] {out_dir / 'metrics.json'}")
    print(f"[peak memory] {metrics['peak_memory_gb']:.2f} GB")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Point-supervised downstream pasture segmentation with LoRA."
    )
    parser.add_argument("--encoder", default="output/mae/encoder.pt")
    parser.add_argument("--data-dir", default="data/chips/downstream")
    parser.add_argument("--out-dir", default="output/downstream")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lora-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--optimizer", choices=("adamw", "adam", "rmsprop"), default="adamw"
    )
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument(
        "--scheduler", choices=("cosine", "step", "none"), default="cosine"
    )
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--step-size", type=int, default=10)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--decoder-depth", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--init", choices=("default", "xavier", "kaiming"), default="default"
    )

    parser.add_argument(
        "--pos-weight",
        type=float,
        default=-1.0,
        help="BCE positive weight; negative = auto (negatives/positives)",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--val-every",
        type=int,
        default=1,
        help="evaluate validation every N epochs (final epoch is always evaluated)",
    )

    parser.add_argument("--amp", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-eval-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--num-visuals", type=int, default=5)
    parser.add_argument("--resume", default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    if args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit("--batch-size and --grad-accum must be positive")
    if args.num_workers < 0:
        raise SystemExit("--num-workers must be non-negative")
    if args.lora_rank < 0 or args.lora_alpha <= 0:
        raise SystemExit("--lora-rank must be >= 0 and --lora-alpha > 0")
    if args.decoder_depth < 1:
        raise SystemExit("--decoder-depth must be positive")
    if not 0.0 <= args.threshold <= 1.0:
        raise SystemExit("--threshold must be in [0, 1]")
    if args.max_steps < 0 or args.max_eval_steps < 0:
        raise SystemExit("--max-steps and --max-eval-steps must be non-negative")
    if args.num_visuals < 0:
        raise SystemExit("--num-visuals must be non-negative")
    if args.val_every < 1:
        raise SystemExit("--val-every must be at least 1")
    if args.patience < 0:
        raise SystemExit("--patience must be non-negative")
    train(args)


if __name__ == "__main__":
    main()
