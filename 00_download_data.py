#!/usr/bin/env python3
"""Download the project data: Landsat ARD tiles and MapBiomas points.

Tiles are fetched with ``rsync`` over SSH for the 46 Goiás tiles, using the
credentials in ``.env`` (copy ``.env.example`` to ``.env``).  The MapBiomas
Brazil-wide CSV is downloaded to a temporary file, filtered to Goiás, and only
``data/goias_pontos_validacao_pastagem_mapbiomas_col6.csv`` is kept.

Examples
--------
    uv run python 00_download_data.py
    uv run python 00_download_data.py --skip-tiles
    uv run python 00_download_data.py --skip-samples --limit-tiles 1
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

BANDS = ("blue", "green", "red", "nir", "swir1", "swir2", "thermal")
DATES = (
    "20200101_20200228",
    "20200301_20200430",
    "20200501_20200630",
    "20200701_20200831",
    "20200901_20201031",
    "20201101_20201231",
)

# 1x1 degree tiles whose intersection with Goiás is non-empty.
GOIAS_TILES = (
    "045W_14S",
    "046W_12S",
    "046W_13S",
    "046W_14S",
    "046W_15S",
    "047W_13S",
    "047W_14S",
    "047W_15S",
    "047W_16S",
    "047W_17S",
    "047W_18S",
    "048W_12S",
    "048W_13S",
    "048W_14S",
    "048W_15S",
    "048W_16S",
    "048W_17S",
    "048W_18S",
    "049W_12S",
    "049W_13S",
    "049W_14S",
    "049W_15S",
    "049W_16S",
    "049W_17S",
    "049W_18S",
    "050W_12S",
    "050W_13S",
    "050W_14S",
    "050W_15S",
    "050W_16S",
    "050W_17S",
    "050W_18S",
    "050W_19S",
    "051W_14S",
    "051W_15S",
    "051W_16S",
    "051W_17S",
    "051W_18S",
    "051W_19S",
    "052W_15S",
    "052W_16S",
    "052W_17S",
    "052W_18S",
    "053W_16S",
    "053W_17S",
    "053W_18S",
)

DEFAULT_POINTS_URL = (
    "https://s3.lapig.iesa.ufg.br/ows/country/BRASIL/csv/"
    "pontos_validacao_pastagem_mapbiomas_col6/"
    "brasil_pontos_validacao_pastagem_mapbiomas_col6.csv"
)
POINTS_FILENAME = "goias_pontos_validacao_pastagem_mapbiomas_col6.csv"
LEGACY_BRAZIL_FILENAME = "brasil_pontos_validacao_pastagem_mapbiomas_col6.csv"
TILE_RE = re.compile(r"^\d{3}W_\d{2}S$")
EXPECTED_TILE_FILES = len(BANDS) * len(DATES)


def human_bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1000
    return f"{size:.2f} TB"


def load_environment(path: Path) -> None:
    if path.is_file():
        load_dotenv(dotenv_path=path, override=False)
        print(f"[env] loaded {path}")
    else:
        print(f"[env] {path} not found; using process environment")


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(
            f"missing {name}; copy .env.example to .env and fill it in"
        )
    return value


# ---------------------------------------------------------------------------
# MapBiomas points
# ---------------------------------------------------------------------------


def download_url(url: str, destination: Path, timeout: int = 180) -> None:
    print(f"[samples] downloading {url}")
    request = urllib.request.Request(
        url, headers={"User-Agent": "trabalho-rna-data-downloader/1.0"}
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        total = int(response.headers.get("Content-Length", "0") or "0")
        downloaded = 0
        last_report = 0
        with open(destination, "wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if downloaded - last_report >= 10 * 1024 * 1024:
                    last_report = downloaded
                    suffix = f" / {human_bytes(total)}" if total else ""
                    print(f"[samples]   {human_bytes(downloaded)}{suffix}", flush=True)
    print(
        f"[samples] downloaded {human_bytes(downloaded)} "
        f"in {time.time() - started:.1f}s"
    )


def filter_points(source: Path, destination: Path, state: str) -> tuple[int, int, Counter]:
    required = {"id", "class_2020", "lat", "long", "uf"}
    with open(source, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if not fieldnames or not required.issubset(fieldnames):
            raise SystemExit(
                f"unexpected CSV columns: {fieldnames}; expected {sorted(required)}"
            )

        total = 0
        kept = 0
        classes: Counter = Counter()
        tmp = destination.with_suffix(destination.suffix + ".tmp")
        try:
            with open(tmp, "w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(
                    out, fieldnames=fieldnames, lineterminator="\n"
                )
                writer.writeheader()
                for row in reader:
                    total += 1
                    if (row.get("uf") or "").strip().upper() != state.upper():
                        continue
                    writer.writerow(row)
                    kept += 1
                    classes[row.get("class_2020", "")] += 1
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    if kept == 0:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"no rows found for state {state!r}")
    os.replace(tmp, destination)
    return total, kept, classes


def download_samples(data_dir: Path, force: bool) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    final = data_dir / POINTS_FILENAME
    legacy = data_dir / LEGACY_BRAZIL_FILENAME

    if final.exists() and not force:
        with open(final, newline="", encoding="utf-8") as handle:
            rows = max(sum(1 for _ in handle) - 1, 0)
        print(f"[samples] already exists: {final} ({rows} rows); use --force to refresh")
        if legacy.exists():
            legacy.unlink()
            print(f"[samples] removed legacy file: {legacy}")
        return

    url = os.environ.get("POINTS_URL", "").strip() or DEFAULT_POINTS_URL
    state = os.environ.get("STATE_CODE", "GO").strip() or "GO"

    fd, tmp_name = tempfile.mkstemp(prefix="mapbiomas_", suffix=".csv")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        download_url(url, tmp_path)
        total, kept, classes = filter_points(tmp_path, final, state)
    finally:
        tmp_path.unlink(missing_ok=True)

    if legacy.exists():
        legacy.unlink()
        print(f"[samples] removed legacy file: {legacy}")

    print(f"[samples] wrote {final}")
    print(f"[samples] {kept} of {total} rows are in {state.upper()}")
    for name, count in sorted(classes.items()):
        print(f"[samples]   {name}: {count}")


# ---------------------------------------------------------------------------
# Landsat tiles over rsync/SSH
# ---------------------------------------------------------------------------


def check_tools(password_auth: bool, have_key: bool) -> None:
    missing = [tool for tool in ("rsync", "ssh") if shutil.which(tool) is None]
    if password_auth and not have_key and shutil.which("setsid") is None:
        missing.append("setsid")
    if missing:
        raise SystemExit(
            "missing required command(s): " + ", ".join(missing)
        )


def build_ssh_command(
    ssh: str,
    port: str,
    key_path: Path | None,
) -> list[str]:
    command = [
        ssh,
        "-p",
        port,
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=30",
    ]
    if key_path is not None:
        command.extend(
            [
                "-i",
                str(key_path),
                "-o",
                "IdentitiesOnly=yes",
                "-o",
                "BatchMode=yes",
            ]
        )
    else:
        command.extend(
            [
                "-o",
                "PreferredAuthentications=password",
                "-o",
                "PubkeyAuthentication=no",
            ]
        )
    return command


def download_tiles(data_dir: Path, limit_tiles: int, force: bool) -> None:
    host = require_env("LAPIG_HOST")
    user = require_env("LAPIG_USER")
    remote_dir = require_env("LAPIG_TILES_DIR")
    if not remote_dir.startswith("/"):
        raise SystemExit("LAPIG_TILES_DIR must be an absolute remote path")
    remote_dir = remote_dir.rstrip("/")

    port = os.environ.get("LAPIG_PORT", "22").strip() or "22"
    password = os.environ.get("LAPIG_PASSWORD", "")
    key_env = os.environ.get("LAPIG_KEY_PATH", "").strip()
    key_path = Path(key_env).expanduser() if key_env else None
    if key_path is not None and not key_path.is_file():
        raise SystemExit(f"LAPIG_KEY_PATH does not exist: {key_path}")
    password_auth = key_path is None
    if password_auth and not password:
        raise SystemExit("set LAPIG_PASSWORD or LAPIG_KEY_PATH in .env")
    if key_path is not None:
        print(f"[tiles] using SSH key {key_path}")

    check_tools(password_auth, key_path is not None)
    rsync = shutil.which("rsync")
    ssh = shutil.which("ssh")
    assert rsync is not None and ssh is not None

    data_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir = data_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    manifest = data_dir / "goias_tiles.txt"
    manifest.write_text("\n".join(GOIAS_TILES) + "\n", encoding="utf-8")
    print(f"[tiles] wrote {manifest} ({len(GOIAS_TILES)} tiles)")

    tiles = list(GOIAS_TILES)
    if limit_tiles:
        if limit_tiles < 0:
            raise SystemExit("--limit-tiles must be non-negative")
        tiles = tiles[:limit_tiles]
    if not tiles:
        raise SystemExit("no tiles selected")

    ssh_command = build_ssh_command(ssh, port, key_path)
    ssh_arg = shlex.join(ssh_command)

    askpass_dir: Path | None = None
    env = os.environ.copy()
    if password_auth:
        askpass_dir = Path(tempfile.mkdtemp(prefix="lapig_askpass_"))
        askpass = askpass_dir / "askpass.sh"
        askpass.write_text(
            '#!/bin/sh\nprintf \'%s\\n\' "$LAPIG_PASSWORD"\n', encoding="utf-8"
        )
        askpass.chmod(0o700)
        env["LAPIG_PASSWORD"] = password
        env["SSH_ASKPASS"] = str(askpass)
        env["SSH_ASKPASS_REQUIRE"] = "force"

    failures: list[str] = []
    started = time.time()
    try:
        for index, tile in enumerate(tiles, start=1):
            if not TILE_RE.match(tile):
                failures.append(f"{tile}: invalid tile id")
                continue

            local_dir = tiles_dir / tile
            local_dir.mkdir(parents=True, exist_ok=True)
            source = f"{user}@{host}:{remote_dir}/{tile}/"
            destination = str(local_dir) + "/"

            command = [
                rsync,
                "-a",
                "--partial",
                "-q",
                "--include=*/",
                "--include=*_m_*2020*.tif",
                "--exclude=*",
            ]
            if force:
                command.append("--ignore-times")
            command.extend(["-e", ssh_arg, source, destination])
            if password_auth:
                assert shutil.which("setsid") is not None
                command = ["setsid", "-w", *command]

            tile_started = time.time()
            result = subprocess.run(
                command,
                env=env,
                capture_output=True,
                text=True,
                timeout=3600,
            )
            if result.returncode != 0:
                failures.append(f"{tile}: rsync exit {result.returncode}")
                print(
                    f"[tiles] {index:02d}/{len(tiles)} {tile}: FAILED "
                    f"(exit {result.returncode})"
                )
                if result.stderr.strip():
                    print(result.stderr.strip())
                continue

            local_files = sorted(local_dir.glob("*_m_*2020*.tif"))
            empty = [path.name for path in local_files if path.stat().st_size == 0]
            if len(local_files) != EXPECTED_TILE_FILES or empty:
                failures.append(
                    f"{tile}: {len(local_files)}/{EXPECTED_TILE_FILES} files"
                )
                print(
                    f"[tiles] {index:02d}/{len(tiles)} {tile}: incomplete "
                    f"({len(local_files)}/{EXPECTED_TILE_FILES} files)"
                )
                continue

            size = sum(path.stat().st_size for path in local_files)
            print(
                f"[tiles] {index:02d}/{len(tiles)} {tile}: "
                f"{len(local_files)} files, {human_bytes(size)}, "
                f"{time.time() - tile_started:.1f}s"
            )
    finally:
        if askpass_dir is not None:
            shutil.rmtree(askpass_dir, ignore_errors=True)

    elapsed = time.time() - started
    if failures:
        print(f"[tiles] finished with {len(failures)} failure(s):")
        for failure in failures:
            print(f"[tiles]   {failure}")
        raise SystemExit(1)
    print(f"[tiles] done: {len(tiles)} tiles in {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Landsat tiles and the Goiás MapBiomas points."
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="environment file (default: .env next to this script)",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="destination data directory (default: data)",
    )
    parser.add_argument("--skip-tiles", action="store_true")
    parser.add_argument("--skip-samples", action="store_true")
    parser.add_argument(
        "--limit-tiles",
        type=int,
        default=0,
        help="download only the first N tiles (0 = all 46)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download samples and tiles even when they exist",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.skip_tiles and args.skip_samples:
        raise SystemExit("--skip-tiles and --skip-samples cannot be used together")

    base_dir = Path(__file__).resolve().parent
    env_path = Path(args.env_file)
    if not env_path.is_absolute():
        env_path = base_dir / env_path
    load_environment(env_path)

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = base_dir / data_dir

    if not args.skip_samples:
        download_samples(data_dir, args.force)
    if not args.skip_tiles:
        download_tiles(data_dir, args.limit_tiles, args.force)


if __name__ == "__main__":
    main()
