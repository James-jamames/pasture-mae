#!/usr/bin/env python3
"""Generate 5x5 chips centred on the MapBiomas pasture validation points.

Each labelled sample becomes exactly one chip with shape ``(7, 6, 5, 5)``
(band, bimonthly date, row, column).  The validation point is the **central
pixel** of the chip, so the supervised task is a single binary decision per
chip: is the centre pixel pasture (``Pastagem Cultivada``) or not?

The uint8 chips are written to a single memory-mappable ``.npy`` file (about
74 MB for all 1,688 samples), together with labels, an index CSV, per-band
statistics, and metadata.  The whole ``data/`` tree is gitignored.

Example
-------
    # All Goiás points (writes data/chips/points/)
    uv run python 01_generate_chips.py

    # Quick check with the first 20 points
    uv run python 01_generate_chips.py --limit-samples 20

    # Regenerate from scratch
    uv run python 01_generate_chips.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import re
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
POSITIVE_CLASS = "Pastagem Cultivada"

# Global pixel-grid anchors.  Tile (cW, rS) is placed at
# gx = (C_REF - c) * GRID_PX, gy = (r - R_REF) * GRID_PX.
C_REF = 54
R_REF = 12

TILE_RE = re.compile(r"^(\d{3})W_(\d{2})S$")

INDEX_FIELDS = [
    "chip_id",
    "sample_id",
    "class_2020",
    "label",
    "tile",
    "tile_row",
    "tile_col",
    "lat",
    "long",
    "invalid_frac",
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
        stats: dict[str, dict[str, float | int]] = {}
        for band_index, band in enumerate(BANDS):
            n = int(self.count[band_index])
            mean = self.total[band_index] / n if n else 0.0
            variance = self.total_sq[band_index] / n - mean * mean if n else 0.0
            stats[band] = {
                "mean": float(mean),
                "std": float(math.sqrt(max(variance, 0.0))),
                "count": n,
            }
        return stats


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise SystemExit(f"{label} not found: {path.resolve()}")


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"{label} not found: {path.resolve()}")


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


def save_npy(path: Path, array: np.ndarray) -> None:
    """Write ``array`` atomically (``np.save`` would append a second .npy)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, array)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Raster reading
# ---------------------------------------------------------------------------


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
    out = np.full((len(BANDS), len(DATES), height, width), NODATA, dtype=np.uint8)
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
                        array = src.read(1, window=Window(lx0, ly0, read_w, read_h))
                    dst = out[
                        band_index,
                        date_index,
                        dst_y : dst_y + read_h,
                        dst_x : dst_x + read_w,
                    ]
                    np.copyto(dst, array, where=array != NODATA)

    return out


# ---------------------------------------------------------------------------
# Points
# ---------------------------------------------------------------------------


def read_points(path: Path, limit: int | None) -> list[dict]:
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
            _, _, c, r, col, row_px = point_to_global(lon, lat)
            class_name = row.get("class_2020", "").strip()
            points.append(
                {
                    "sample_id": sample_id,
                    "class_2020": class_name,
                    "label": 1 if class_name == POSITIVE_CLASS else 0,
                    "lat": lat,
                    "long": lon,
                    "tile": tile_id(c, r),
                    "tile_row": row_px,
                    "tile_col": col,
                }
            )

    points.sort(key=lambda item: item["sample_id"])
    if limit:
        points = points[:limit]
    for point in points:
        if not (0 <= point["tile_row"] < TILE_PX and 0 <= point["tile_col"] < TILE_PX):
            raise ValueError(f"point outside its tile: {point}")
    return points


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate(args: argparse.Namespace) -> None:
    out = Path(args.out)
    tiles_dir = Path(args.tiles_dir)
    points_file = Path(args.points)

    require_dir(tiles_dir, "tiles directory")
    require_file(points_file, "points CSV")
    if args.chip_size < 3:
        raise SystemExit("--chip-size must be at least 3")

    points = read_points(points_file, args.limit_samples)
    if not points:
        raise SystemExit("no points to process")

    available = existing_tiles(tiles_dir)
    point_tiles = {point["tile"] for point in points}
    missing = sorted(point_tiles - available)
    if missing:
        raise SystemExit(
            "missing tile directories: " + ", ".join(missing[:5])
        )

    index_path = out / "index.csv"
    if index_path.exists() and not args.overwrite:
        raise SystemExit(
            f"{out} already contains generated chips; pass --overwrite to replace them"
        )
    out.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[dict]] = {}
    for point in points:
        groups.setdefault(point["tile"], []).append(point)

    started = time.time()
    margin = args.chip_size // 2
    padded_size = TILE_PX + 2 * margin
    stats = BandStats()
    chips: list[np.ndarray] = []
    labels: list[int] = []
    rows: list[dict] = []
    dropped: list[dict] = []

    def drop(point: dict, reason: str) -> None:
        dropped.append(
            {
                "sample_id": point["sample_id"],
                "class_2020": point["class_2020"],
                "tile": point["tile"],
                "tile_row": point["tile_row"],
                "tile_col": point["tile_col"],
                "lat": point["lat"],
                "long": point["long"],
                "reason": reason,
            }
        )

    for number, tile in enumerate(sorted(groups), start=1):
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

        for point in sorted(groups[tile], key=lambda item: item["sample_id"]):
            center_row = point["tile_row"] + margin
            center_col = point["tile_col"] + margin
            center_values = padded[:, :, center_row, center_col]
            if not bool((center_values != NODATA).any()):
                drop(point, "centre pixel is NoData in all bands/dates")
                continue

            origin_y = center_row - margin
            origin_x = center_col - margin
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

            invalid_frac = float((chip == NODATA).mean())
            if invalid_frac > args.max_invalid_frac:
                drop(
                    point,
                    f"invalid fraction {invalid_frac:.3f} exceeds "
                    f"{args.max_invalid_frac:.3f}",
                )
                continue

            chip = np.ascontiguousarray(chip)
            offset = len(chips)
            chips.append(chip)
            labels.append(int(point["label"]))
            stats.add_chip(chip)
            rows.append(
                {
                    "chip_id": f"{point['sample_id']}_{args.chip_size}",
                    "sample_id": point["sample_id"],
                    "class_2020": point["class_2020"],
                    "label": int(point["label"]),
                    "tile": tile,
                    "tile_row": point["tile_row"],
                    "tile_col": point["tile_col"],
                    "lat": point["lat"],
                    "long": point["long"],
                    "invalid_frac": f"{invalid_frac:.6f}",
                    "offset": offset,
                }
            )

        print(
            f"[{number:02d}/{len(groups)}] {tile}: "
            f"{len(rows)} kept, {len(dropped)} dropped so far, "
            f"{time.time() - tile_started:.1f}s",
            flush=True,
        )
        del padded
        gc.collect()

    if not chips:
        raise SystemExit("no valid chips generated")

    chip_array = np.stack(chips, axis=0)
    label_array = np.asarray(labels, dtype=np.uint8)
    save_npy(out / "chips.npy", chip_array)
    save_npy(out / "labels.npy", label_array)
    write_csv(out / "index.csv", INDEX_FIELDS, rows)
    write_csv(out / "dropped.csv", DROPPED_FIELDS, dropped)

    positives = int(label_array.sum())
    stats_dict = {
        "bands": list(BANDS),
        "dates": list(DATES),
        "chip_size": args.chip_size,
        "nodata": NODATA,
        "dtype": "uint8",
        "channel_order": ["band", "time", "height", "width"],
        "label_pixel": [args.chip_size // 2, args.chip_size // 2],
        "band_stats": stats.to_dict(),
        "normalization": (
            "Per-band mean/std over valid (non-255) chip pixels. Divide raw "
            "uint8 values by 255 first, then subtract mean/255 and divide by "
            "std/255."
        ),
    }
    write_json(out / "stats.json", stats_dict)

    metadata = {
        "points_file": str(points_file),
        "tiles_dir": str(tiles_dir),
        "chip_size": args.chip_size,
        "label_pixel": [args.chip_size // 2, args.chip_size // 2],
        "max_invalid_frac": args.max_invalid_frac,
        "limit_samples": args.limit_samples,
        "samples_requested": len(points),
        "samples_kept": int(label_array.size),
        "samples_dropped": len(dropped),
        "positive_class": POSITIVE_CLASS,
        "positive": positives,
        "negative": int(label_array.size - positives),
        "chips_shape": list(chip_array.shape),
        "chips_bytes": int(chip_array.nbytes),
        "elapsed_seconds": time.time() - started,
    }
    write_json(out / "metadata.json", metadata)

    print(
        f"[done] {args.out}: {label_array.size} chips "
        f"({positives} pasture / {label_array.size - positives} non-pasture), "
        f"{len(dropped)} dropped, {chip_array.nbytes / 1e6:.1f} MB, "
        f"{time.time() - started:.1f}s"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 5x5 chips centred on the MapBiomas pasture validation "
            "points, for central-pixel classification."
        )
    )
    parser.add_argument(
        "--points",
        default="data/goias_pontos_validacao_pastagem_mapbiomas_col6.csv",
        help="MapBiomas points CSV filtered to Goiás",
    )
    parser.add_argument("--tiles-dir", default="data/tiles")
    parser.add_argument("--out", default="data/chips/points")
    parser.add_argument(
        "--chip-size", type=int, default=5, help="spatial size (default 5)"
    )
    parser.add_argument(
        "--max-invalid-frac",
        type=float,
        default=1.0,
        help=(
            "drop chips whose NoData fraction exceeds this value (default 1.0: "
            "keep every chip with a valid centre)"
        ),
    )
    parser.add_argument(
        "--limit-samples",
        type=int,
        default=0,
        help="only use the first N points (0 = all)",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generate(args)


if __name__ == "__main__":
    main()
