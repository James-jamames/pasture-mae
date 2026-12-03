#!/usr/bin/env python3
"""Generate 224x224 Landsat ARD chips for the pasture-segmentation project.

Two subcommands write PyTorch-friendly data under ``data/chips``:

    mae          overlapping, unlabeled chips for masked-autoencoder pretraining
    downstream   four chips per labeled point for point-supervised fine-tuning

Chips are stored as uint8 ``.npy`` shards shaped ``(N, C, T, H, W)`` with
``C = 7`` bands, ``T = 6`` bimonthly dates, ``H = W = 224``.  That layout can be
opened with ``np.load(path, mmap_mode="r")`` and consumed by a
``torch.utils.data.Dataset``/``DataLoader`` without loading a shard into RAM.

Examples
--------
    uv run python 01_generate_chips.py mae --limit-tiles 1
    uv run python 01_generate_chips.py downstream --limit-samples 20

    uv run python 01_generate_chips.py mae
    uv run python 01_generate_chips.py downstream
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

# ---------------------------------------------------------------------------
# Source data layout
# ---------------------------------------------------------------------------

BANDS = ("blue", "green", "red", "nir", "swir1", "swir2", "thermal")
DATES = (
    "20200101_20200228",
    "20200301_20200430",
    "20200501_20200630",
    "20200701_20200831",
    "20200901_20201031",
    "20201101_20201231",
)

TILE_PX = 4004  # each GeoTIFF is 4004 x 4004
GRID_PX = 4000  # one degree at 0.00025 deg (~30 m)
PIXEL_DEG = 0.00025
NODATA = 255

# Global pixel-grid anchors.  Tile (cW, rS) is placed at
# gx = (C_REF - c) * GRID_PX, gy = (r - R_REF) * GRID_PX.
C_REF = 54
R_REF = 12

TILE_RE = re.compile(r"^(\d{3})W_(\d{2})S$")

MAE_FIELDS = [
    "chip_id",
    "shard",
    "offset",
    "tile",
    "row",
    "col",
    "invalid_frac",
]

DOWNSTREAM_FIELDS = [
    "chip_id",
    "sample_id",
    "class_2020",
    "tile",
    "tile_row",
    "tile_col",
    "lat",
    "long",
    "label_row",
    "label_col",
    "invalid_frac",
    "shard",
    "offset",
]

DROPPED_FIELDS = [
    "sample_id",
    "class_2020",
    "tile",
    "tile_row",
    "tile_col",
    "lat",
    "long",
    "reason",
]


# ---------------------------------------------------------------------------
# Tile / coordinate helpers
# ---------------------------------------------------------------------------


def parse_tile(tile: str) -> tuple[int, int]:
    match = TILE_RE.match(tile)
    if match is None:
        raise ValueError(f"invalid tile id: {tile!r}")
    return int(match.group(1)), int(match.group(2))


def tile_id(c: int, r: int) -> str:
    return f"{c:03d}W_{r:02d}S"


def tile_origin(c: int, r: int) -> tuple[int, int]:
    """Global pixel origin (north-west corner) of tile (c, r)."""
    return (C_REF - c) * GRID_PX, (r - R_REF) * GRID_PX


def tile_upper_left(c: int, r: int) -> tuple[float, float]:
    """Longitude/latitude of the tile's upper-left pixel corner."""
    return -(c + 1) - 0.0005, -r + 0.0005


def point_to_tile(lon: float, lat: float) -> tuple[int, int]:
    return math.floor(-lon), math.floor(-lat)


def point_to_tile_pixel(lon: float, lat: float, c: int, r: int) -> tuple[int, int]:
    """Return (col, row) of a point inside its containing tile."""
    ul_lon, ul_lat = tile_upper_left(c, r)
    col = math.floor((lon - ul_lon) / PIXEL_DEG)
    row = math.floor((ul_lat - lat) / PIXEL_DEG)
    return col, row


def point_to_global(lon: float, lat: float) -> tuple[int, int, int, int, int, int]:
    """Return (gx, gy, c, r, col, row) for a point."""
    c, r = point_to_tile(lon, lat)
    col, row = point_to_tile_pixel(lon, lat, c, r)
    gx0, gy0 = tile_origin(c, r)
    return gx0 + col, gy0 + row, c, r, col, row


def read_tiles(tiles_file: Path) -> list[str]:
    tiles: list[str] = []
    for line in tiles_file.read_text(encoding="utf-8").splitlines():
        tile = line.strip()
        if not tile or tile.startswith("#"):
            continue
        parse_tile(tile)
        tiles.append(tile)
    return sorted(set(tiles))


def existing_tiles(tiles_dir: Path) -> set[str]:
    tiles: set[str] = set()
    for path in tiles_dir.iterdir():
        if path.is_dir() and TILE_RE.match(path.name):
            tiles.add(path.name)
    return tiles


def band_path(tiles_dir: Path, tile: str, band: str, date: str) -> Path:
    return (
        tiles_dir
        / tile
        / f"{band}_glad.swa.ard2_m_30m_s_{date}_go_epsg.4326_v1.tif"
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


class BandStats:
    """Accumulate per-band sum / sum-of-squares over valid (non-255) pixels."""

    def __init__(self) -> None:
        self.total = np.zeros(len(BANDS), dtype=np.float64)
        self.total_sq = np.zeros(len(BANDS), dtype=np.float64)
        self.count = np.zeros(len(BANDS), dtype=np.int64)

    def add(self, band_index: int, array: np.ndarray) -> None:
        valid = array != NODATA
        values = array[valid].astype(np.float64, copy=False)
        self.total[band_index] += float(values.sum())
        if values.size:
            self.total_sq[band_index] += float(np.dot(values, values))
        self.count[band_index] += int(values.size)

    def add_chip(self, chip: np.ndarray) -> None:
        for band_index in range(len(BANDS)):
            for date_index in range(len(DATES)):
                self.add(band_index, chip[band_index, date_index])

    def to_dict(self) -> dict[str, dict[str, float | int]]:
        return {
            "sum": {b: float(self.total[i]) for i, b in enumerate(BANDS)},
            "sumsq": {b: float(self.total_sq[i]) for i, b in enumerate(BANDS)},
            "count": {b: int(self.count[i]) for i, b in enumerate(BANDS)},
        }


def merge_stats_parts(parts_dir: Path, args: argparse.Namespace) -> dict:
    total = {b: 0.0 for b in BANDS}
    total_sq = {b: 0.0 for b in BANDS}
    count = {b: 0 for b in BANDS}

    for path in sorted(parts_dir.glob("*_stats.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for band in BANDS:
            total[band] += float(data["sum"][band])
            total_sq[band] += float(data["sumsq"][band])
            count[band] += int(data["count"][band])

    band_stats = {}
    for band in BANDS:
        n = count[band]
        mean = total[band] / n if n else 0.0
        variance = total_sq[band] / n - mean * mean if n else 0.0
        band_stats[band] = {
            "mean": mean,
            "std": math.sqrt(max(variance, 0.0)),
            "count": n,
        }

    return {
        "bands": list(BANDS),
        "dates": list(DATES),
        "chip_size": args.chip_size,
        "nodata": NODATA,
        "dtype": "uint8",
        "channel_order": ["band", "time", "height", "width"],
        "band_stats": band_stats,
        "normalization": "mean/std are on raw uint8 values (0-255); divide by 255 first if desired",
    }


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise SystemExit(f"{label} not found: {path.resolve()}")


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"{label} not found: {path.resolve()}")


def ensure_output(out: Path, overwrite: bool) -> None:
    """Create the output tree; all generated directories are created on demand."""
    out.mkdir(parents=True, exist_ok=True)
    shards = out / "shards"
    parts = out / "parts"
    if overwrite:
        shutil.rmtree(shards, ignore_errors=True)
        shutil.rmtree(parts, ignore_errors=True)
        for name in ("index.csv", "dropped.csv", "stats.json", "metadata.json"):
            (out / name).unlink(missing_ok=True)
    shards.mkdir(parents=True, exist_ok=True)
    parts.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def merge_csv_parts(parts: list[Path], out: Path, fieldnames: list[str]) -> int:
    rows: list[dict] = []
    for path in sorted(parts):
        with open(path, newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    write_csv(out, fieldnames, rows)
    return len(rows)


# ---------------------------------------------------------------------------
# Raster reading
# ---------------------------------------------------------------------------


def load_tile_stack(
    tiles_dir: Path, tile: str, stats: BandStats | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(band, date, row, col)`` for a tile and its invalid-pixel mask."""
    stack = np.empty((len(BANDS), len(DATES), TILE_PX, TILE_PX), dtype=np.uint8)
    invalid = np.zeros((TILE_PX, TILE_PX), dtype=bool)

    for band_index, band in enumerate(BANDS):
        for date_index, date in enumerate(DATES):
            path = band_path(tiles_dir, tile, band, date)
            with rasterio.open(path) as src:
                array = src.read(1)
            if array.shape != (TILE_PX, TILE_PX):
                raise ValueError(f"unexpected shape {array.shape} in {path}")
            stack[band_index, date_index] = array
            invalid |= array == NODATA
            if stats is not None:
                stats.add(band_index, array)

    return stack, invalid


def read_mosaic_region(
    tiles_dir: Path,
    available: set[str],
    gx0: int,
    gy0: int,
    width: int,
    height: int,
) -> np.ndarray:
    """Read a (band, date, height, width) window from the tile mosaic.

    Adjacent tiles overlap by 4 pixels.  Every overlapping pixel is read, but
    NoData values never overwrite valid ones.
    """
    out = np.full(
        (len(BANDS), len(DATES), height, width), NODATA, dtype=np.uint8
    )
    gx1 = gx0 + width - 1
    gy1 = gy0 + height - 1

    c_lo = C_REF - (gx1 // GRID_PX) - 1
    c_hi = C_REF - (gx0 // GRID_PX) + 1
    r_lo = R_REF + (gy0 // GRID_PX) - 1
    r_hi = R_REF + (gy1 // GRID_PX) + 1

    for c in range(c_lo, c_hi + 1):
        tx0 = (C_REF - c) * GRID_PX
        if tx0 > gx1 or tx0 + TILE_PX - 1 < gx0:
            continue
        for r in range(r_lo, r_hi + 1):
            ty0 = (r - R_REF) * GRID_PX
            if ty0 > gy1 or ty0 + TILE_PX - 1 < gy0:
                continue
            tile = tile_id(c, r)
            if tile not in available:
                continue

            ix0 = max(gx0, tx0)
            ix1 = min(gx1, tx0 + TILE_PX - 1)
            iy0 = max(gy0, ty0)
            iy1 = min(gy1, ty0 + TILE_PX - 1)
            if ix0 > ix1 or iy0 > iy1:
                continue

            lx0 = ix0 - tx0
            ly0 = iy0 - ty0
            read_w = ix1 - ix0 + 1
            read_h = iy1 - iy0 + 1
            dst_x = ix0 - gx0
            dst_y = iy0 - gy0

            for band_index, band in enumerate(BANDS):
                for date_index, date in enumerate(DATES):
                    path = band_path(tiles_dir, tile, band, date)
                    with rasterio.open(path) as src:
                        array = src.read(
                            1, window=Window(lx0, ly0, read_w, read_h)
                        )
                    dst = out[
                        band_index,
                        date_index,
                        dst_y : dst_y + read_h,
                        dst_x : dst_x + read_w,
                    ]
                    np.copyto(dst, array, where=array != NODATA)

    return out


# ---------------------------------------------------------------------------
# Chip geometry
# ---------------------------------------------------------------------------


def window_positions(size: int, chip: int, stride: int) -> list[int]:
    last = size - chip
    if last < 0:
        raise ValueError(f"chip size {chip} is larger than raster size {size}")
    positions = list(range(0, last + 1, stride))
    if not positions or positions[-1] != last:
        positions.append(last)
    return positions


def chip_positions(
    sample_id: int, count: int, chip: int, seed: int
) -> np.ndarray:
    """Deterministic (row, col) label positions inside the four chips."""
    seed_seq = np.random.SeedSequence([seed, int(sample_id)])
    rng = np.random.default_rng(seed_seq)
    return rng.integers(0, chip, size=(count, 2), dtype=np.int64)


# ---------------------------------------------------------------------------
# MAE chips
# ---------------------------------------------------------------------------


def generate_mae(args: argparse.Namespace) -> None:
    out = Path(args.out)
    tiles_dir = Path(args.tiles_dir)
    tiles_file = Path(args.tiles_file)

    require_dir(tiles_dir, "tiles directory")
    require_file(tiles_file, "tiles manifest")
    tiles = read_tiles(tiles_file)
    if args.limit_tiles:
        tiles = tiles[: args.limit_tiles]
    if not tiles:
        raise SystemExit("no tiles to process")

    missing = [tile for tile in tiles if not (tiles_dir / tile).is_dir()]
    if missing:
        raise SystemExit(f"missing tile directories: {', '.join(missing[:5])}")

    ensure_output(out, args.overwrite)

    started = time.time()
    total_chips = 0
    for index, tile in enumerate(tiles, start=1):
        shard = out / "shards" / f"{tile}.npy"
        part = out / "parts" / f"{tile}.csv"
        stats_part = out / "parts" / f"{tile}_stats.json"

        if shard.exists() and part.exists() and stats_part.exists():
            print(f"[mae] {index:02d}/{len(tiles)} {tile}: already done, skipping")
            continue

        tile_started = time.time()
        stats = BandStats()
        stack, invalid = load_tile_stack(tiles_dir, tile, stats=stats)
        positions = window_positions(TILE_PX, args.chip_size, args.stride)

        windows: list[tuple[int, int, float]] = []
        skipped = 0
        for row in positions:
            for col in positions:
                invalid_frac = float(
                    invalid[
                        row : row + args.chip_size, col : col + args.chip_size
                    ].mean()
                )
                if invalid_frac <= args.max_invalid_frac:
                    windows.append((row, col, invalid_frac))
                else:
                    skipped += 1

        tmp = shard.with_suffix(".npy.tmp")
        shard_array = np.lib.format.open_memmap(
            tmp,
            mode="w+",
            dtype=np.uint8,
            shape=(len(windows), len(BANDS), len(DATES), args.chip_size, args.chip_size),
        )
        rows: list[dict] = []
        for offset, (row, col, invalid_frac) in enumerate(windows):
            chip = stack[
                :,
                :,
                row : row + args.chip_size,
                col : col + args.chip_size,
            ]
            shard_array[offset] = chip
            rows.append(
                {
                    "chip_id": f"{tile}_{row:04d}_{col:04d}",
                    "shard": f"shards/{tile}.npy",
                    "offset": offset,
                    "tile": tile,
                    "row": row,
                    "col": col,
                    "invalid_frac": f"{invalid_frac:.6f}",
                }
            )
        shard_array.flush()
        del shard_array
        os.replace(tmp, shard)

        write_csv(part, MAE_FIELDS, rows)
        write_json(stats_part, stats.to_dict())

        total_chips += len(rows)
        elapsed = time.time() - tile_started
        print(
            f"[mae] {index:02d}/{len(tiles)} {tile}: "
            f"{len(rows)} chips, {skipped} skipped, {elapsed:.1f}s"
        )

        del stack, invalid
        gc.collect()

    shard_files = sorted((out / "shards").glob("*.npy"))
    total_index = merge_csv_parts(
        sorted((out / "parts").glob("*.csv")), out / "index.csv", MAE_FIELDS
    )
    stats = merge_stats_parts(out / "parts", args)
    stats["chips"] = total_index
    stats["tiles"] = len(tiles)
    stats["stride"] = args.stride
    stats["max_invalid_frac"] = args.max_invalid_frac
    write_json(out / "stats.json", stats)

    size_bytes = sum(path.stat().st_size for path in shard_files)
    write_json(
        out / "metadata.json",
        {
            "mode": "mae",
            "args": vars(args),
            "chips": total_index,
            "tiles": len(tiles),
            "shard_files": len(shard_files),
            "shard_bytes": size_bytes,
            "elapsed_seconds": time.time() - started,
        },
    )
    print(
        f"[mae] done: {total_index} chips across {len(shard_files)} shards, "
        f"{size_bytes / 1e9:.1f} GB, {time.time() - started:.1f}s"
    )


# ---------------------------------------------------------------------------
# Downstream chips
# ---------------------------------------------------------------------------


def read_points(path: Path, chip: int, limit: int | None) -> list[dict]:
    points: list[dict] = []
    seen: set[int] = set()
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                sample_id = int(row["id"])
                lat = float(row["lat"])
                lon = float(row["long"])
            except (KeyError, TypeError, ValueError):
                continue
            if sample_id in seen:
                raise ValueError(f"duplicate sample id {sample_id}")
            seen.add(sample_id)
            gx, gy, c, r, col, row_px = point_to_global(lon, lat)
            points.append(
                {
                    "sample_id": sample_id,
                    "class_2020": row.get("class_2020", ""),
                    "lat": lat,
                    "long": lon,
                    "tile": tile_id(c, r),
                    "tile_row": row_px,
                    "tile_col": col,
                    "gx": gx,
                    "gy": gy,
                }
            )

    points.sort(key=lambda item: item["sample_id"])
    if limit:
        points = points[:limit]
    for point in points:
        if not (0 <= point["tile_row"] < TILE_PX and 0 <= point["tile_col"] < TILE_PX):
            raise ValueError(f"point outside tile: {point}")
    return points


def generate_downstream(args: argparse.Namespace) -> None:
    out = Path(args.out)
    tiles_dir = Path(args.tiles_dir)
    points_file = Path(args.points)

    require_dir(tiles_dir, "tiles directory")
    require_file(points_file, "points CSV")
    points = read_points(points_file, args.chip_size, args.limit_samples)
    if not points:
        raise SystemExit("no points to process")

    ensure_output(out, args.overwrite)
    available = existing_tiles(tiles_dir)

    groups: dict[str, list[dict]] = {}
    for point in points:
        groups.setdefault(point["tile"], []).append(point)

    started = time.time()
    margin = args.chip_size - 1
    padded_size = TILE_PX + 2 * margin
    dropped_all: list[dict] = []

    for index, tile in enumerate(sorted(groups), start=1):
        shard = out / "shards" / f"{tile}.npy"
        part = out / "parts" / f"{tile}.csv"
        stats_part = out / "parts" / f"{tile}_stats.json"
        dropped_part = out / "parts" / f"{tile}_dropped.csv"

        if (
            shard.exists()
            and part.exists()
            and stats_part.exists()
            and dropped_part.exists()
        ):
            with open(dropped_part, newline="", encoding="utf-8") as handle:
                dropped_all.extend(csv.DictReader(handle))
            print(
                f"[downstream] {index:02d}/{len(groups)} {tile}: "
                "already done, skipping"
            )
            continue

        tile_started = time.time()
        c, r = parse_tile(tile)
        tx0, ty0 = tile_origin(c, r)
        padded = read_mosaic_region(
            tiles_dir,
            available,
            tx0 - margin,
            ty0 - margin,
            padded_size,
            padded_size,
        )

        tile_points = sorted(groups[tile], key=lambda item: item["sample_id"])
        valid_points: list[dict] = []
        dropped: list[dict] = []
        for point in tile_points:
            label = padded[
                :,
                :,
                point["tile_row"] + margin,
                point["tile_col"] + margin,
            ]
            if bool((label != NODATA).any()):
                valid_points.append(point)
            else:
                dropped.append(
                    {
                        "sample_id": point["sample_id"],
                        "class_2020": point["class_2020"],
                        "tile": tile,
                        "tile_row": point["tile_row"],
                        "tile_col": point["tile_col"],
                        "lat": point["lat"],
                        "long": point["long"],
                        "reason": "label pixel is NoData in all bands/dates",
                    }
                )

        count = len(valid_points) * args.chips_per_sample
        tmp = shard.with_suffix(".npy.tmp")
        shard_array = np.lib.format.open_memmap(
            tmp,
            mode="w+",
            dtype=np.uint8,
            shape=(count, len(BANDS), len(DATES), args.chip_size, args.chip_size),
        )

        stats = BandStats()
        rows: list[dict] = []
        for point_index, point in enumerate(valid_points):
            positions = chip_positions(
                point["sample_id"],
                args.chips_per_sample,
                args.chip_size,
                args.seed,
            )
            for chip_index in range(args.chips_per_sample):
                label_row = int(positions[chip_index, 0])
                label_col = int(positions[chip_index, 1])
                origin_x = point["tile_col"] + margin - label_col
                origin_y = point["tile_row"] + margin - label_row
                chip = padded[
                    :,
                    :,
                    origin_y : origin_y + args.chip_size,
                    origin_x : origin_x + args.chip_size,
                ]
                if chip.shape[2:] != (args.chip_size, args.chip_size):
                    raise RuntimeError(
                        f"bad chip shape {chip.shape} for sample {point['sample_id']}"
                    )

                offset = point_index * args.chips_per_sample + chip_index
                shard_array[offset] = chip
                stats.add_chip(chip)
                invalid_frac = float((chip == NODATA).mean())
                rows.append(
                    {
                        "chip_id": f"{point['sample_id']}_{chip_index}",
                        "sample_id": point["sample_id"],
                        "class_2020": point["class_2020"],
                        "tile": tile,
                        "tile_row": point["tile_row"],
                        "tile_col": point["tile_col"],
                        "lat": point["lat"],
                        "long": point["long"],
                        "label_row": label_row,
                        "label_col": label_col,
                        "invalid_frac": f"{invalid_frac:.6f}",
                        "shard": f"shards/{tile}.npy",
                        "offset": offset,
                    }
                )

        shard_array.flush()
        del shard_array
        os.replace(tmp, shard)

        write_csv(part, DOWNSTREAM_FIELDS, rows)
        write_json(stats_part, stats.to_dict())
        write_csv(dropped_part, DROPPED_FIELDS, dropped)
        dropped_all.extend(dropped)

        elapsed = time.time() - tile_started
        print(
            f"[downstream] {index:02d}/{len(groups)} {tile}: "
            f"{len(valid_points)} samples, {len(rows)} chips, "
            f"{len(dropped)} dropped, {elapsed:.1f}s"
        )

        del padded
        gc.collect()

    shard_files = sorted((out / "shards").glob("*.npy"))
    total_index = merge_csv_parts(
        sorted((out / "parts").glob("[0-9][0-9][0-9]W_[0-9][0-9]S.csv")),
        out / "index.csv",
        DOWNSTREAM_FIELDS,
    )
    merge_csv_parts(
        sorted((out / "parts").glob("*_dropped.csv")),
        out / "dropped.csv",
        DROPPED_FIELDS,
    )
    stats = merge_stats_parts(out / "parts", args)
    stats["chips"] = total_index
    stats["samples"] = total_index // args.chips_per_sample if total_index else 0
    stats["dropped_samples"] = len(dropped_all)
    write_json(out / "stats.json", stats)

    size_bytes = sum(path.stat().st_size for path in shard_files)
    write_json(
        out / "metadata.json",
        {
            "mode": "downstream",
            "args": vars(args),
            "samples": total_index // args.chips_per_sample if total_index else 0,
            "chips": total_index,
            "dropped_samples": len(dropped_all),
            "shard_files": len(shard_files),
            "shard_bytes": size_bytes,
            "elapsed_seconds": time.time() - started,
        },
    )
    print(
        f"[downstream] done: {total_index} chips, "
        f"{len(dropped_all)} samples dropped, {len(shard_files)} shards, "
        f"{size_bytes / 1e9:.1f} GB, {time.time() - started:.1f}s"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 224x224 chips for MAE pretraining and downstream fine-tuning."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    mae = subparsers.add_parser("mae", help="overlapping unlabeled chips")
    mae.add_argument("--tiles-dir", default="data/tiles")
    mae.add_argument("--tiles-file", default="data/goias_tiles.txt")
    mae.add_argument("--out", default="data/chips/selfsupervised")
    mae.add_argument("--chip-size", type=int, default=224)
    mae.add_argument("--stride", type=int, default=168, help="168 = 25%% overlap")
    mae.add_argument("--max-invalid-frac", type=float, default=0.5)
    mae.add_argument("--limit-tiles", type=int, default=0)
    mae.add_argument("--overwrite", action="store_true")

    downstream = subparsers.add_parser(
        "downstream", help="point-supervised chips with random label positions"
    )
    downstream.add_argument(
        "--points", default="data/goias_pontos_validacao_pastagem_mapbiomas_col6.csv"
    )
    downstream.add_argument("--tiles-dir", default="data/tiles")
    downstream.add_argument("--out", default="data/chips/downstream")
    downstream.add_argument("--chip-size", type=int, default=224)
    downstream.add_argument("--chips-per-sample", type=int, default=4)
    downstream.add_argument("--seed", type=int, default=42)
    downstream.add_argument("--limit-samples", type=int, default=0)
    downstream.add_argument("--overwrite", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "mae":
        generate_mae(args)
    elif args.command == "downstream":
        generate_downstream(args)
    else:  # pragma: no cover - argparse enforces the choices
        parser.error(f"unknown command {args.command!r}")


if __name__ == "__main__":
    main()
