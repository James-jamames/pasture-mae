#!/usr/bin/env python3
"""Two-stream spatial-temporal masked autoencoder for Landsat chip pretraining.

The spatial stream processes the six static frames.  The temporal stream
processes central frame differences (a cheap, deterministic motion signal for
bimonthly composites).  Both streams use 3D convolutional token encoders; their
features are fused before a 3D convolutional decoder reconstructs the chip.

Training produces masked-reconstruction metrics and five random chip figures
(original vs reconstruction) under ``--out-dir``.

Examples
--------
    uv run python 02_train_mae.py --num-chips 64 --epochs 1 --device cpu
    uv run python 02_train_mae.py --num-chips 0 --epochs 50 --amp auto
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
import time
from collections import OrderedDict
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
CHIP_SIZE = 224


# ---------------------------------------------------------------------------
# Reproducibility / device
# ---------------------------------------------------------------------------


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but no CUDA device is available")
    return torch.device(name)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_metadata(data_dir: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    index_path = data_dir / "index.csv"
    stats_path = data_dir / "stats.json"
    if not index_path.is_file():
        raise SystemExit(f"missing {index_path}; run 01_generate_chips.py mae first")
    if not stats_path.is_file():
        raise SystemExit(f"missing {stats_path}; run 01_generate_chips.py mae first")

    with open(index_path, newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    if not records:
        raise SystemExit(f"{index_path} is empty")

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    means = np.array(
        [float(stats["band_stats"][band]["mean"]) for band in BANDS],
        dtype=np.float32,
    )
    stds = np.array(
        [float(stats["band_stats"][band]["std"]) for band in BANDS],
        dtype=np.float32,
    )
    stds = np.where(stds > 0, stds, 1.0)
    return records, means, stds


def select_indices(total: int, num_chips: int, seed: int) -> np.ndarray:
    if num_chips < 0:
        raise SystemExit("--num-chips must be non-negative")
    rng = np.random.default_rng(seed)
    if num_chips > 0:
        if num_chips > total:
            raise SystemExit(
                f"--num-chips {num_chips} exceeds the {total} available chips"
            )
        indices = rng.choice(total, size=num_chips, replace=False)
    else:
        indices = np.arange(total)
    rng.shuffle(indices)
    return indices.astype(np.int64)


def split_indices(
    indices: np.ndarray, val_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 <= val_fraction < 1.0:
        raise SystemExit("--val-fraction must be in [0, 1)")
    n = len(indices)
    if n < 2 or val_fraction == 0.0:
        return indices, np.empty(0, dtype=np.int64)
    val_n = int(round(n * val_fraction))
    val_n = max(1, min(val_n, n - 1))
    return indices[val_n:], indices[:val_n]


class ChipDataset(Dataset):
    """Memmap-backed chip dataset with per-band normalization."""

    def __init__(
        self,
        data_dir: Path,
        records: list[dict],
        indices: np.ndarray,
        means: np.ndarray,
        stds: np.ndarray,
        cache_size: int = 4,
    ) -> None:
        self.data_dir = data_dir
        self.records = records
        self.indices = np.asarray(indices, dtype=np.int64)
        self.cache_size = cache_size
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.mean01 = (means / 255.0).astype(np.float32).reshape(7, 1, 1, 1)
        self.std01 = np.maximum(stds / 255.0, 1e-6).astype(np.float32).reshape(
            7, 1, 1, 1
        )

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

    def fetch(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        record = self.records[index]
        shard = self._get_shard(record["shard"])
        raw = np.array(shard[int(record["offset"])], dtype=np.uint8, copy=True)
        valid = raw != NODATA
        image = raw.astype(np.float32) / 255.0
        image = (image - self.mean01) / self.std01
        image[~valid] = 0.0
        return (
            torch.from_numpy(image),
            torch.from_numpy(valid),
            index,
        )

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        return self.fetch(int(self.indices[position]))


# ---------------------------------------------------------------------------
# Model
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
    """Residual 3D convolution block."""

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
    """Central difference along the time axis, with one-sided edges."""
    steps = x.shape[2]
    if steps == 1:
        return torch.zeros_like(x)
    out = torch.empty_like(x)
    out[:, :, 0] = x[:, :, 1] - x[:, :, 0]
    if steps > 2:
        out[:, :, 1:-1] = 0.5 * (x[:, :, 2:] - x[:, :, :-2])
    out[:, :, -1] = x[:, :, -1] - x[:, :, -2]
    return out


class TwoStreamMaskedAutoencoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 7,
        dim: int = 128,
        patch: int = 16,
        size: int = CHIP_SIZE,
        steps: int = len(DATES),
        spatial_depth: int = 3,
        temporal_depth: int = 3,
        decoder_depth: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if size % patch != 0:
            raise ValueError("patch size must divide the chip size")
        self.in_channels = in_channels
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
            *[
                ConvBlock3D(dim, (1, 3, 3), dropout)
                for _ in range(spatial_depth)
            ]
        )
        self.temporal_encoder = nn.Sequential(
            *[
                ConvBlock3D(dim, (3, 3, 3), dropout)
                for _ in range(temporal_depth)
            ]
        )
        self.fusion = nn.Sequential(
            nn.Conv3d(2 * dim, dim, kernel_size=1, bias=False),
            nn.GroupNorm(math.gcd(8, dim), dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            *[ConvBlock3D(dim, (3, 3, 3), dropout) for _ in range(decoder_depth)]
        )
        self.head = nn.ConvTranspose3d(
            dim,
            in_channels,
            kernel_size=(1, patch, patch),
            stride=(1, patch, patch),
        )

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token_spatial, std=0.02)
        nn.init.trunc_normal_(self.mask_token_temporal, std=0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if x.shape[1:] != (self.in_channels, self.steps, self.size, self.size):
            raise ValueError(
                f"expected (B,{self.in_channels},{self.steps},"
                f"{self.size},{self.size}), got {tuple(x.shape)}"
            )
        if mask.shape[1:] != (self.steps, self.grid_h, self.grid_w):
            raise ValueError(
                f"expected mask (B,{self.steps},{self.grid_h},{self.grid_w}), "
                f"got {tuple(mask.shape)}"
            )

        pixel_mask = (
            mask.repeat_interleave(self.patch, dim=2)
            .repeat_interleave(self.patch, dim=3)
            .unsqueeze(1)
        )
        masked_input = x * (~pixel_mask).to(dtype=x.dtype)
        differences = temporal_difference(masked_input)

        spatial = self.spatial_embed(masked_input)
        temporal = self.temporal_embed(differences)

        token_mask = mask.unsqueeze(1)
        spatial = torch.where(token_mask, self.mask_token_spatial, spatial)
        temporal = torch.where(token_mask, self.mask_token_temporal, temporal)
        spatial = spatial + self.pos_embed
        temporal = temporal + self.pos_embed

        spatial = self.spatial_encoder(spatial)
        temporal = self.temporal_encoder(temporal)
        fused = self.fusion(torch.cat((spatial, temporal), dim=1))
        return self.head(self.decoder(fused))


def make_mask(
    batch: int,
    steps: int,
    grid_h: int,
    grid_w: int,
    ratio: float,
    mode: str,
    generator: torch.Generator,
) -> torch.Tensor:
    if not 0.0 < ratio < 1.0:
        raise ValueError("mask ratio must be in (0, 1)")
    if mode == "tube":
        mask = (
            torch.rand(batch, 1, grid_h, grid_w, generator=generator) < ratio
        ).repeat(1, steps, 1, 1)
    else:
        mask = torch.rand(batch, steps, grid_h, grid_w, generator=generator) < ratio

    flat = mask.reshape(batch, -1)
    empty = ~flat.any(dim=1)
    if bool(empty.any()):
        count = int(empty.sum())
        picks = torch.randint(0, flat.shape[1], (count,), generator=generator)
        flat[empty, picks] = True
    return mask


def masked_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    valid: torch.Tensor,
    patch: int,
    loss_type: str,
) -> torch.Tensor:
    pixel_mask = (
        mask.repeat_interleave(patch, dim=2)
        .repeat_interleave(patch, dim=3)
        .unsqueeze(1)
    )
    weights = pixel_mask & valid
    difference = prediction - target
    error = difference.abs() if loss_type == "l1" else difference.square()
    denominator = weights.sum()
    if denominator == 0:
        return prediction.sum() * 0.0
    return (error * weights).sum() / denominator


def init_weights(model: nn.Module, mode: str) -> None:
    if mode == "default":
        return
    for module in model.modules():
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
            if mode == "xavier":
                nn.init.xavier_uniform_(module.weight)
            elif mode == "kaiming":
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            if module.bias is not None:
                nn.init.zeros_(module.bias)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    mean01: torch.Tensor,
    std01: torch.Tensor,
    use_amp: bool,
    mask_generator: torch.Generator,
) -> dict[str, Any]:
    model.eval()
    count = torch.zeros(7, dtype=torch.float64)
    abs_sum = torch.zeros(7, dtype=torch.float64)
    sq_sum = torch.zeros(7, dtype=torch.float64)
    loss_sum = 0.0
    loss_count = 0.0

    for x, valid, _ in loader:
        x = x.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        mask = make_mask(
            x.shape[0],
            len(DATES),
            model.grid_h,
            model.grid_w,
            args.mask_ratio,
            args.mask_mode,
            mask_generator,
        ).to(device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            prediction = model(x, mask)

        pixel_mask = (
            mask.repeat_interleave(args.patch_size, dim=2)
            .repeat_interleave(args.patch_size, dim=3)
            .unsqueeze(1)
        )
        weights = pixel_mask & valid
        prediction01 = prediction * std01 + mean01
        target01 = x * std01 + mean01
        difference = prediction01 - target01

        count += weights.sum(dim=(0, 2, 3, 4)).double().cpu()
        abs_sum += (difference.abs() * weights).sum(dim=(0, 2, 3, 4)).double().cpu()
        sq_sum += (difference.square() * weights).sum(dim=(0, 2, 3, 4)).double().cpu()

        normalized_error = prediction - x
        if args.loss == "l1":
            normalized_error = normalized_error.abs()
        else:
            normalized_error = normalized_error.square()
        loss_sum += float((normalized_error * weights).sum())
        loss_count += float(weights.sum())

    total_count = float(count.sum())
    if total_count == 0 or loss_count == 0:
        raise RuntimeError("evaluation found no valid masked pixels")

    mse = float(sq_sum.sum()) / total_count
    rmse = math.sqrt(mse)
    psnr = 20.0 * math.log10(1.0 / rmse) if rmse > 0 else 99.0
    mae = float(abs_sum.sum()) / total_count
    per_band_rmse = {
        band: (
            math.sqrt(float(sq_sum[i]) / float(count[i]))
            if count[i] > 0
            else 0.0
        )
        for i, band in enumerate(BANDS)
    }
    per_band_mae = {
        band: (float(abs_sum[i]) / float(count[i]) if count[i] > 0 else 0.0)
        for i, band in enumerate(BANDS)
    }

    return {
        "loss": loss_sum / loss_count,
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "psnr": psnr,
        "per_band_rmse": per_band_rmse,
        "per_band_mae": per_band_mae,
        "valid_pixels": int(total_count),
    }


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------


def _rgb_image(
    array: np.ndarray, valid: np.ndarray, low: float, high: float
) -> np.ndarray:
    rgb = np.stack((array[2], array[1], array[0]), axis=-1)
    rgb = np.clip((rgb - low) / max(high - low, 1e-6), 0.0, 1.0)
    rgb[~valid] = 0.0
    return rgb


def save_visual(
    original: np.ndarray,
    reconstruction: np.ndarray,
    valid: np.ndarray,
    chip_id: str,
    rmse: float,
    output_path: Path,
) -> None:
    valid_rgb = valid[2] & valid[1] & valid[0]
    values = np.stack((original[2], original[1], original[0]), axis=-1)[valid_rgb]
    if values.size:
        low, high = np.percentile(values, (2, 98))
    else:
        low, high = 0.0, 1.0
    if high <= low:
        high = low + 1e-6

    original_rgb = _rgb_image(original, valid_rgb, low, high)
    reconstruction_rgb = _rgb_image(reconstruction, valid_rgb, low, high)

    fig, axes = plt.subplots(2, 6, figsize=(18, 6.5))
    for step in range(6):
        axes[0, step].imshow(original_rgb[step], interpolation="nearest")
        axes[0, step].set_title(DATE_LABELS[step], fontsize=10)
        axes[0, step].axis("off")
        axes[1, step].imshow(reconstruction_rgb[step], interpolation="nearest")
        axes[1, step].axis("off")

    fig.text(0.012, 0.73, "Original", rotation=90, va="center", fontsize=12)
    fig.text(0.012, 0.30, "Reconstruction", rotation=90, va="center", fontsize=12)
    fig.suptitle(f"{chip_id} | masked reconstruction | RMSE={rmse:.4f}", fontsize=13)
    fig.tight_layout(rect=(0.03, 0.0, 1.0, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def generate_visuals(
    model: nn.Module,
    dataset: ChipDataset,
    selected: np.ndarray,
    records: list[dict],
    args: argparse.Namespace,
    device: torch.device,
    mean01: torch.Tensor,
    std01: torch.Tensor,
    output_dir: Path,
) -> list[Path]:
    if args.num_visuals <= 0:
        return []
    pool = np.asarray(selected, dtype=np.int64)
    rng = np.random.default_rng(args.seed + 2000)
    count = min(args.num_visuals, len(pool))
    chosen = rng.choice(pool, size=count, replace=False)

    model.eval()
    paths: list[Path] = []
    for number, index in enumerate(chosen):
        x, valid, _ = dataset.fetch(int(index))
        x = x.unsqueeze(0).to(device)
        valid = valid.unsqueeze(0).to(device)
        generator = torch.Generator().manual_seed(args.seed + 3000 + number)
        mask = make_mask(
            1,
            len(DATES),
            model.grid_h,
            model.grid_w,
            args.mask_ratio,
            args.mask_mode,
            generator,
        ).to(device)
        prediction = model(x, mask)

        original01 = (x * std01 + mean01)[0].float()
        prediction01 = (prediction * std01 + mean01)[0].float()
        pixel_mask = (
            mask.repeat_interleave(args.patch_size, dim=2)
            .repeat_interleave(args.patch_size, dim=3)
            .unsqueeze(1)
        )
        weights = (pixel_mask & valid).squeeze(0)
        difference = prediction01 - original01
        denominator = float(weights.sum())
        rmse = (
            math.sqrt(float((difference.square() * weights).sum()) / denominator)
            if denominator
            else 0.0
        )

        original = np.clip(original01.cpu().numpy(), 0.0, 1.0)
        reconstruction = np.clip(prediction01.cpu().numpy(), 0.0, 1.0)
        valid_np = valid[0].cpu().numpy()
        chip_id = records[int(index)]["chip_id"]
        path = output_dir / f"{chip_id}.png"
        save_visual(original, reconstruction, valid_np, chip_id, rmse, path)
        paths.append(path)
        print(f"[visual] {path} (masked RMSE={rmse:.4f})")

    return paths


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def learning_rate_for_epoch(epoch: int, args: argparse.Namespace) -> float:
    if args.scheduler == "none":
        return args.lr
    warmup = max(0, args.warmup_epochs)
    if epoch < warmup:
        return args.lr * float(epoch + 1) / float(warmup)
    progress = (epoch - warmup) / max(1, args.epochs - warmup)
    if args.scheduler == "cosine":
        minimum = args.lr * 0.01
        return minimum + 0.5 * (args.lr - minimum) * (
            1.0 + math.cos(math.pi * progress)
        )
    if args.scheduler == "step":
        factor = 0.1 ** int((epoch - warmup) // max(1, args.step_size))
        return args.lr * factor
    raise ValueError(args.scheduler)


def peak_memory_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / 1e9
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(usage) / (1024.0 * 1024.0)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed, args.deterministic)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    use_amp = args.amp == "on" or (args.amp == "auto" and device.type == "cuda")
    if args.amp == "on" and device.type != "cuda":
        print("[warn] AMP is only enabled on CUDA; running CPU in float32")
        use_amp = False
    if device.type == "cuda" and not args.deterministic:
        torch.backends.cudnn.benchmark = True

    data_dir = Path(args.data_dir)
    records, means, stds = load_metadata(data_dir)
    selected = select_indices(len(records), args.num_chips, args.seed)
    train_indices, val_indices = split_indices(selected, args.val_fraction)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir = out_dir / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "selected_indices.npy", selected)
    np.save(out_dir / "train_indices.npy", train_indices)
    np.save(out_dir / "val_indices.npy", val_indices)
    (out_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2) + "\n", encoding="utf-8"
    )

    dataset = ChipDataset(data_dir, records, selected, means, stds)
    train_dataset = ChipDataset(data_dir, records, train_indices, means, stds)
    val_dataset = ChipDataset(data_dir, records, val_indices, means, stds)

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
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=train_generator,
        worker_init_fn=worker_init,
        **loader_kwargs,
    )
    if len(val_dataset) > 0:
        eval_dataset = val_dataset
    else:
        eval_dataset = dataset
    eval_loader = DataLoader(
        eval_dataset,
        shuffle=False,
        worker_init_fn=worker_init,
        **loader_kwargs,
    )

    model = TwoStreamMaskedAutoencoder(
        in_channels=len(BANDS),
        dim=args.embed_dim,
        patch=args.patch_size,
        size=CHIP_SIZE,
        steps=len(DATES),
        spatial_depth=args.depth,
        temporal_depth=args.depth,
        decoder_depth=args.decoder_depth,
        dropout=args.dropout,
    ).to(device)
    init_weights(model, args.init)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    mean01 = torch.tensor(means / 255.0, dtype=torch.float32, device=device).view(
        1, 7, 1, 1, 1
    )
    std01 = (
        torch.tensor(stds / 255.0, dtype=torch.float32, device=device)
        .clamp(min=1e-6)
        .view(1, 7, 1, 1, 1)
    )

    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    elif args.optimizer == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    elif args.optimizer == "rmsprop":
        optimizer = torch.optim.RMSprop(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    else:
        raise ValueError(args.optimizer)

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except TypeError:  # pragma: no cover - older PyTorch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 0
    best_val = float("inf")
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
        best_val = float(checkpoint.get("best_val", best_val))
        print(f"[resume] {checkpoint_path} at epoch {start_epoch}")

    print(f"[setup] device={device} amp={use_amp} parameters={parameter_count:,}")
    print(
        f"[setup] selected={len(selected)} train={len(train_indices)} "
        f"val={len(val_indices)}"
    )
    print(
        f"[setup] patch={args.patch_size} grid={model.grid_h}x{model.grid_w} "
        f"steps={len(DATES)} mask={args.mask_mode}@{args.mask_ratio}"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    csv_path = out_dir / "metrics.csv"
    fields = [
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "val_mse",
        "val_mae",
        "val_rmse",
        "val_psnr",
    ] + [f"rmse_{band}" for band in BANDS]
    history: list[dict[str, Any]] = []
    csv_exists = csv_path.is_file()
    if args.resume:
        metrics_path = out_dir / "metrics.json"
        if metrics_path.is_file():
            try:
                history = list(
                    json.loads(metrics_path.read_text(encoding="utf-8")).get(
                        "history", []
                    )
                )
            except (OSError, json.JSONDecodeError):
                history = []
        if not history and csv_exists:
            with open(csv_path, newline="", encoding="utf-8") as previous:
                for row in csv.DictReader(previous):
                    parsed: dict[str, Any] = {}
                    for key, value in row.items():
                        try:
                            parsed[key] = float(value)
                        except (TypeError, ValueError):
                            parsed[key] = value
                    history.append(parsed)

    append = args.resume and csv_exists
    with open(
        csv_path, "a" if append else "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        if not append:
            writer.writeheader()

        for epoch in range(start_epoch, args.epochs):
            epoch_started = time.time()
            lr = learning_rate_for_epoch(epoch, args)
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            mask_generator = torch.Generator().manual_seed(args.seed + epoch)
            running_loss = 0.0
            running_steps = 0
            micro = 0
            optimizer.zero_grad(set_to_none=True)

            for step, (x, valid, _) in enumerate(train_loader):
                x = x.to(device, non_blocking=True)
                valid = valid.to(device, non_blocking=True)
                mask = make_mask(
                    x.shape[0],
                    len(DATES),
                    model.grid_h,
                    model.grid_w,
                    args.mask_ratio,
                    args.mask_mode,
                    mask_generator,
                ).to(device, non_blocking=True)

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    prediction = model(x, mask)
                    loss = masked_loss(
                        prediction,
                        x,
                        mask,
                        valid,
                        args.patch_size,
                        args.loss,
                    )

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
                        f"loss={float(loss.detach()):.5f} lr={lr:.2e}",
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
            eval_generator = torch.Generator().manual_seed(args.seed + 1000)
            val = evaluate(
                model,
                eval_loader,
                device,
                args,
                mean01,
                std01,
                use_amp,
                eval_generator,
            )

            row = {
                "epoch": epoch + 1,
                "lr": lr,
                "train_loss": train_loss,
                "val_loss": val["loss"],
                "val_mse": val["mse"],
                "val_mae": val["mae"],
                "val_rmse": val["rmse"],
                "val_psnr": val["psnr"],
            }
            for band in BANDS:
                row[f"rmse_{band}"] = val["per_band_rmse"][band]
            writer.writerow(row)
            handle.flush()
            history.append(row)

            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_val": best_val,
                "config": vars(args),
            }
            torch.save(payload, out_dir / "last.pt")
            if val["loss"] < best_val:
                best_val = val["loss"]
                payload["best_val"] = best_val
                torch.save(payload, out_dir / "best.pt")

            print(
                f"[epoch {epoch + 1}/{args.epochs}] "
                f"train_loss={train_loss:.5f} val_loss={val['loss']:.5f} "
                f"mse={val['mse']:.5f} mae={val['mae']:.5f} "
                f"rmse={val['rmse']:.5f} psnr={val['psnr']:.2f} "
                f"lr={lr:.2e} time={time.time() - epoch_started:.1f}s",
                flush=True,
            )

    best_path = out_dir / "best.pt"
    best_epoch = args.epochs
    if best_path.is_file():
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        best_epoch = int(checkpoint.get("epoch", -1)) + 1
        print(f"[eval] loaded {best_path}")

    eval_generator = torch.Generator().manual_seed(args.seed + 1000)
    final = evaluate(
        model, eval_loader, device, args, mean01, std01, use_amp, eval_generator
    )

    print("\n[eval] masked reconstruction metrics (valid pixels only)")
    print(f"  MSE   {final['mse']:.6f}")
    print(f"  MAE   {final['mae']:.6f}")
    print(f"  RMSE  {final['rmse']:.6f}")
    print(f"  PSNR  {final['psnr']:.2f} dB")
    print("  per-band RMSE:")
    for band in BANDS:
        print(
            f"    {band:8s} {final['per_band_rmse'][band]:.6f} "
            f"(MAE {final['per_band_mae'][band]:.6f})"
        )

    model_config = {
        "architecture": "TwoStreamMaskedAutoencoder",
        "in_channels": len(BANDS),
        "dim": args.embed_dim,
        "patch_size": args.patch_size,
        "size": CHIP_SIZE,
        "steps": len(DATES),
        "spatial_depth": args.depth,
        "temporal_depth": args.depth,
        "decoder_depth": args.decoder_depth,
        "dropout": args.dropout,
        "spatial_kernel": [1, 3, 3],
        "temporal_kernel": [3, 3, 3],
    }
    data_config = {
        "bands": list(BANDS),
        "dates": list(DATES),
        "date_labels": list(DATE_LABELS),
        "chip_size": CHIP_SIZE,
        "nodata": NODATA,
        "band_mean": means.tolist(),
        "band_std": stds.tolist(),
        "normalization": "(raw / 255 - mean / 255) / (std / 255)",
    }
    encoder_state = {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith("decoder.") and not key.startswith("head.")
    }
    final_model_path = out_dir / "final_model.pt"
    encoder_path = out_dir / "encoder.pt"
    torch.save(
        {
            "checkpoint_type": "mae_pretrained",
            "model": model.state_dict(),
            "encoder": encoder_state,
            "config": vars(args),
            "model_config": model_config,
            "data_config": data_config,
            "metrics": final,
            "epoch": best_epoch,
            "best_val_loss": best_val,
            "source": "02_train_mae.py",
        },
        final_model_path,
    )
    torch.save(
        {
            "checkpoint_type": "mae_encoder",
            "encoder": encoder_state,
            "config": vars(args),
            "model_config": model_config,
            "data_config": data_config,
            "epoch": best_epoch,
            "best_val_loss": best_val,
            "source": "02_train_mae.py",
        },
        encoder_path,
    )
    print(f"[done] final model: {final_model_path}")
    print(f"[done] encoder: {encoder_path}")

    metrics = {
        "config": vars(args),
        "model_config": model_config,
        "data_config": data_config,
        "device": str(device),
        "amp": use_amp,
        "parameters": parameter_count,
        "selected_chips": len(selected),
        "train_chips": len(train_indices),
        "val_chips": len(val_indices),
        "best_val_loss": best_val,
        "final": final,
        "history": history,
        "visuals": [],
        "checkpoints": {
            "final_model": str(final_model_path),
            "encoder": str(encoder_path),
            "best": str(best_path),
            "last": str(out_dir / "last.pt"),
        },
        "peak_memory_gb": peak_memory_gb(device),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[done] metrics (before visuals): {metrics_path}")

    visual_paths: list[Path] = []
    try:
        visual_paths = generate_visuals(
            model,
            dataset,
            selected,
            records,
            args,
            device,
            mean01,
            std01,
            visuals_dir,
        )
    except Exception as exc:  # keep metrics/model if only visuals fail
        print(f"[warn] visual generation failed: {exc}")

    if visual_paths:
        print("[visual] saved:")
        for path in visual_paths:
            print(f"  {path}")
    metrics["visuals"] = [str(path) for path in visual_paths]
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[done] metrics: {metrics_path}")
    print(f"[done] peak memory: {metrics['peak_memory_gb']:.2f} GB")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a two-stream spatial-temporal masked autoencoder."
    )
    parser.add_argument(
        "--data-dir", default="data/chips/selfsupervised", help="chip output dir"
    )
    parser.add_argument("--out-dir", default="output/mae", help="output dir")
    parser.add_argument(
        "--num-chips",
        type=int,
        default=0,
        help="0 = all chips; otherwise a random subset of this many",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument(
        "--optimizer", choices=("adamw", "adam", "rmsprop"), default="adamw"
    )
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument(
        "--scheduler", choices=("cosine", "step", "none"), default="cosine"
    )
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--step-size", type=int, default=10)
    parser.add_argument(
        "--init", choices=("default", "xavier", "kaiming"), default="default"
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--mask-ratio", type=float, default=0.6)
    parser.add_argument(
        "--mask-mode", choices=("random", "tube"), default="random"
    )
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--decoder-depth", type=int, default=3)
    parser.add_argument("--loss", choices=("mse", "l1"), default="mse")
    parser.add_argument("--val-fraction", type=float, default=0.1)

    parser.add_argument("--amp", choices=("auto", "on", "off"), default="auto")
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto"
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="limit batches per epoch (0 = all); useful for smoke tests",
    )
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--num-visuals", type=int, default=5)
    parser.add_argument("--resume", default="", help="checkpoint path to resume")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    if args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit("--batch-size and --grad-accum must be positive")
    if args.num_workers < 0:
        raise SystemExit("--num-workers must be non-negative")
    if args.num_visuals < 0:
        raise SystemExit("--num-visuals must be non-negative")
    if args.patch_size < 1 or CHIP_SIZE % args.patch_size != 0:
        raise SystemExit("--patch-size must divide 224")
    if args.embed_dim < 8:
        raise SystemExit("--embed-dim must be at least 8")
    if not 0.0 < args.mask_ratio < 1.0:
        raise SystemExit("--mask-ratio must be in (0, 1)")
    if not 0.0 <= args.val_fraction < 1.0:
        raise SystemExit("--val-fraction must be in [0, 1)")
    train(args)


if __name__ == "__main__":
    main()
