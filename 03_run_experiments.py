#!/usr/bin/env python3
"""Run the supervised hyperparameter comparison for the point classifier.

The assignment requires at least two options for each of: initialization,
learning rate, learning-rate schedule, momentum, optimizer, and
regularization.  This runner executes one variant per choice, all with the same
tile split and data, then aggregates the results.

Per-run artifacts (checkpoints, figures, logs) go to the gitignored
``output/experiments/<run>/``.  Small tracked reports go to ``experiments/``:
``summary.json``, ``results.csv``, ``summary.md``, and ``figures/``.

Examples
--------
    uv run python 03_run_experiments.py --list
    uv run python 03_run_experiments.py --dry-run
    uv run python 03_run_experiments.py --smoke --only baseline
    uv run python 03_run_experiments.py
    uv run python 03_run_experiments.py --summarize-only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent

# One axis is varied at a time from the baseline.  The variant strings map to
# 02_train_classifier.py command-line options.
RUNS: list[dict[str, Any]] = [
    {"name": "baseline", "args": []},
    {"name": "init_xavier", "args": ["--init", "xavier"]},
    {"name": "init_kaiming", "args": ["--init", "kaiming"]},
    {"name": "lr_1e-4", "args": ["--lr", "1e-4"]},
    {"name": "sched_step", "args": ["--scheduler", "step"]},
    {"name": "sched_none", "args": ["--scheduler", "none"]},
    {"name": "opt_adam", "args": ["--optimizer", "adam"]},
    {"name": "opt_rmsprop", "args": ["--optimizer", "rmsprop"]},
    {"name": "momentum_0.99", "args": ["--momentum", "0.99"]},
    {"name": "reg_dropout_0.2", "args": ["--dropout", "0.2"]},
    {"name": "reg_wd_0.1", "args": ["--weight-decay", "0.1"]},
]

AXES: dict[str, list[str]] = {
    "initialization": ["baseline", "init_xavier", "init_kaiming"],
    "learning_rate": ["baseline", "lr_1e-4"],
    "schedule": ["baseline", "sched_step", "sched_none"],
    "momentum": ["baseline", "momentum_0.99"],
    "optimizer": ["baseline", "opt_adam", "opt_rmsprop"],
    "regularization": ["baseline", "reg_dropout_0.2", "reg_wd_0.1"],
}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def parse_names(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def selected_runs(args: argparse.Namespace) -> list[dict[str, Any]]:
    names = {run["name"] for run in RUNS}
    only = parse_names(args.only)
    skip = parse_names(args.skip) or set()
    if only is not None:
        unknown = only - names
        if unknown:
            raise SystemExit(f"unknown --only names: {sorted(unknown)}")
    unknown_skip = skip - names
    if unknown_skip:
        raise SystemExit(f"unknown --skip names: {sorted(unknown_skip)}")
    result = [
        run
        for run in RUNS
        if (only is None or run["name"] in only) and run["name"] not in skip
    ]
    if not result:
        raise SystemExit("no runs selected")
    return result


def run_process(command: list[str], log_path: Path) -> int:
    """Run a child, stream its log to stdout, and kill its group on Ctrl-C."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] {' '.join(command)}", flush=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n\n===== {now()} =====\n{' '.join(command)}\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return process.wait()
        except KeyboardInterrupt:
            print("\n[interrupt] terminating child process group...")
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise


def state_path(out_dir: Path) -> Path:
    return out_dir / "state.json"


def load_state(out_dir: Path) -> dict[str, Any]:
    data = read_json(state_path(out_dir))
    if data is None:
        return {"runs": {}}
    data.setdefault("runs", {})
    return data


def save_state(out_dir: Path, state: dict[str, Any]) -> None:
    write_json(state_path(out_dir), state)


# ---------------------------------------------------------------------------
# Training child
# ---------------------------------------------------------------------------


def training_command(
    args: argparse.Namespace, run: dict[str, Any], run_dir: Path
) -> list[str]:
    epochs = 2 if args.smoke else args.epochs
    max_steps = 5 if args.smoke else 0
    num_workers = 0 if args.smoke else args.num_workers
    amp = "off" if args.smoke else args.amp
    command = [
        sys.executable,
        str(ROOT / "02_train_classifier.py"),
        "--data-dir",
        str(args.data_dir),
        "--out-dir",
        str(run_dir),
        "--seed",
        str(args.seed),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(num_workers),
        "--num-visuals",
        str(args.num_visuals),
        "--patience",
        str(args.patience),
        "--amp",
        amp,
        "--device",
        args.device,
    ]
    if max_steps:
        command.extend(["--max-steps", str(max_steps)])
    command.extend(run["args"])
    return command


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def run_entry(
    name: str,
    variant: list[str],
    metrics: dict[str, Any],
    elapsed_seconds: float | None,
) -> dict[str, Any]:
    config = metrics["config"]
    test = metrics["test"]
    val = metrics["val"]
    return {
        "name": name,
        "variant": variant,
        "elapsed_seconds": elapsed_seconds,
        "config": {
            key: config.get(key)
            for key in (
                "init",
                "optimizer",
                "lr",
                "scheduler",
                "momentum",
                "weight_decay",
                "dropout",
                "augment",
                "batch_size",
                "epochs",
                "seed",
            )
        },
        "threshold": 0.5,
        "val_f1": val["f1"],
        "val_balanced_accuracy": val["balanced_accuracy"],
        "test_accuracy": test["accuracy"],
        "test_precision": test["precision"],
        "test_recall": test["recall"],
        "test_f1": test["f1"],
        "test_balanced_accuracy": test["balanced_accuracy"],
        "test_auc": test["auc"],
        "test_support": test["support"],
        "confusion": {
            "tp": test["tp"],
            "fp": test["fp"],
            "tn": test["tn"],
            "fn": test["fn"],
        },
        "best_epoch": metrics.get("best_epoch"),
        "parameters": metrics.get("parameters"),
        "history": metrics.get("history", []),
    }


def collect_runs(
    runs: list[dict[str, Any]], out_dir: Path, state: dict[str, Any]
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for run in runs:
        run_dir = out_dir / run["name"]
        metrics = read_json(run_dir / "metrics.json")
        if metrics is None:
            print(f"[warn] no metrics for {run['name']}; skipping")
            continue
        elapsed = state["runs"].get(run["name"], {}).get("elapsed_seconds")
        entries.append(run_entry(run["name"], run["args"], metrics, elapsed))
    entries.sort(key=lambda item: (-item["test_f1"], -item["test_auc"]))
    return entries


def write_results_csv(entries: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "run",
        "variant",
        "init",
        "optimizer",
        "lr",
        "scheduler",
        "momentum",
        "weight_decay",
        "dropout",
        "val_f1",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_balanced_accuracy",
        "test_auc",
        "test_support",
        "best_epoch",
        "elapsed_seconds",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for entry in entries:
            row = {"run": entry["name"], "variant": " ".join(entry["variant"])}
            for key in (
                "init",
                "optimizer",
                "lr",
                "scheduler",
                "momentum",
                "weight_decay",
                "dropout",
            ):
                row[key] = entry["config"].get(key)
            for key in (
                "val_f1",
                "test_accuracy",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_balanced_accuracy",
                "test_auc",
                "test_support",
                "best_epoch",
                "elapsed_seconds",
            ):
                value = entry[key]
                row[key] = "" if value is None else value
            writer.writerow(row)


def write_summary_md(summary: dict[str, Any], path: Path) -> None:
    entries = summary["runs"]
    lines = [
        "# Hyperparameter experiments — spatial-temporal point classifier",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "All runs use the same tile-level split, data, architecture, and "
        "augmentation. Each variant changes one choice from the baseline. "
        "Test metrics use a fixed 0.5 threshold.",
        "",
        "## Results",
        "",
        "| Run | Init | Optimizer | LR | Schedule | Momentum | WD | Dropout | "
        "Val F1 | Test F1 | Test bal. acc. | Test AUC |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in entries:
        config = entry["config"]
        lines.append(
            f"| {entry['name']} | {config['init']} | {config['optimizer']} | "
            f"{config['lr']} | {config['scheduler']} | {config['momentum']} | "
            f"{config['weight_decay']} | {config['dropout']} | "
            f"{entry['val_f1']:.4f} | {entry['test_f1']:.4f} | "
            f"{entry['test_balanced_accuracy']:.4f} | {entry['test_auc']:.4f} |"
        )
    lines += ["", "## Axis variants (test F1)", ""]
    by_name = {entry["name"]: entry for entry in entries}
    for axis, names in summary["axes"].items():
        present = [name for name in names if name in by_name]
        if not present:
            continue
        lines.append(
            f"- **{axis}**: "
            + ", ".join(
                f"{name}={by_name[name]['test_f1']:.4f}" for name in present
            )
        )
    if entries:
        best = entries[0]
        lines += [
            "",
            "## Best run",
            "",
            f"- **{best['name']}** (`{' '.join(best['variant']) or 'baseline'}`)",
            f"- Test F1: {best['test_f1']:.4f}",
            f"- Test accuracy: {best['test_accuracy']:.4f}",
            f"- Test balanced accuracy: {best['test_balanced_accuracy']:.4f}",
            f"- Test AUC: {best['test_auc']:.4f}",
            f"- Confusion matrix (tn, fp, fn, tp): "
            f"{best['confusion']['tn']}, {best['confusion']['fp']}, "
            f"{best['confusion']['fn']}, {best['confusion']['tp']}",
            "",
            "All runs use a fixed 0.5 decision threshold.",
        ]
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_test_f1(entries: list[dict[str, Any]], path: Path) -> None:
    if not entries:
        return
    ordered = sorted(entries, key=lambda item: item["test_f1"])
    names = [entry["name"] for entry in ordered]
    values = [entry["test_f1"] for entry in ordered]
    fig, axis = plt.subplots(figsize=(8, max(3.0, 0.35 * len(names) + 1.5)))
    bars = axis.barh(names, values, color="tab:green")
    axis.set_xlabel("test F1")
    axis.set_title("Test F1 by run")
    axis.set_xlim(0.0, max(0.65, max(values) + 0.05))
    for bar, value in zip(bars, values):
        axis.text(
            value + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=8,
        )
    axis.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_val_curves(entries: list[dict[str, Any]], path: Path) -> None:
    if not entries:
        return
    fig, axis = plt.subplots(figsize=(8, 5))
    for entry in entries:
        history = entry["history"]
        if not history:
            continue
        axis.plot(
            [row["epoch"] for row in history],
            [row["val_f1"] for row in history],
            marker="o",
            markersize=2.5,
            linewidth=1.2,
            label=entry["name"],
        )
    axis.set_xlabel("epoch")
    axis.set_ylabel("validation F1")
    axis.set_title("Validation F1 curves")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_axis_effects(
    summary: dict[str, Any], path: Path
) -> None:
    entries = summary["runs"]
    if not entries:
        return
    by_name = {entry["name"]: entry for entry in entries}
    axes = list(summary["axes"].items())
    columns = 3
    rows = int(np.ceil(len(axes) / columns))
    fig, grid = plt.subplots(rows, columns, figsize=(12, 3.2 * rows))
    grid = np.atleast_1d(grid).ravel()
    for axis, (axis_name, names) in zip(grid, axes):
        present = [name for name in names if name in by_name]
        if not present:
            axis.axis("off")
            continue
        values = [by_name[name]["test_f1"] for name in present]
        bars = axis.bar(range(len(present)), values, color="tab:blue")
        axis.set_xticks(range(len(present)))
        axis.set_xticklabels(present, rotation=25, ha="right", fontsize=7)
        axis.set_ylim(0.0, max(0.65, max(values) + 0.05))
        axis.set_title(axis_name.replace("_", " ").title(), fontsize=9)
        axis.set_ylabel("test F1", fontsize=8)
        axis.grid(axis="y", alpha=0.3)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.005,
                f"{value:.3f}",
                ha="center",
                fontsize=7,
            )
    for axis in grid[len(axes) :]:
        axis.axis("off")
    fig.suptitle("Effect of each training choice on test F1", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_best_confusion(entry: dict[str, Any], path: Path) -> None:
    confusion = entry["confusion"]
    matrix = np.array(
        [[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]],
        dtype=int,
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
        f"Best run: {entry['name']}\nF1={entry['test_f1']:.3f} "
        f"bal={entry['test_balanced_accuracy']:.3f}",
        fontsize=10,
    )
    fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def copy_best_figures(
    best: dict[str, Any], out_dir: Path, figures_dir: Path
) -> None:
    run_figures = out_dir / best["name"] / "figures"
    for source_name, target_name in (
        ("examples.png", "best_examples.png"),
        ("training_curves.png", "best_training_curves.png"),
        ("roc.png", "best_roc.png"),
    ):
        source = run_figures / source_name
        if source.is_file():
            shutil.copyfile(source, figures_dir / target_name)


def aggregate(
    runs: list[dict[str, Any]],
    args: argparse.Namespace,
    state: dict[str, Any],
) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    summary_dir = Path(args.summary_dir)
    figures_dir = summary_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    entries = collect_runs(runs, out_dir, state)
    if not entries:
        raise SystemExit("no completed runs to summarise")

    summary = {
        "generated_at": now(),
        "data_dir": str(args.data_dir),
        "seed": args.seed,
        "epochs": 2 if args.smoke else args.epochs,
        "axes": AXES,
        "runs": entries,
        "best_run": entries[0]["name"],
        "best_test_f1": entries[0]["test_f1"],
    }
    write_json(summary_dir / "summary.json", summary)
    write_results_csv(entries, summary_dir / "results.csv")
    write_summary_md(summary, summary_dir / "summary.md")
    plot_test_f1(entries, figures_dir / "test_f1_ranking.png")
    plot_val_curves(entries, figures_dir / "val_curves.png")
    plot_axis_effects(summary, figures_dir / "axis_effects.png")
    plot_best_confusion(entries[0], figures_dir / "best_confusion.png")
    copy_best_figures(entries[0], out_dir, figures_dir)
    print(
        f"[summary] best={entries[0]['name']} test_f1={entries[0]['test_f1']:.4f} "
        f"-> {summary_dir}"
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the supervised hyperparameter suite for the central-pixel "
            "spatial-temporal classifier."
        )
    )
    parser.add_argument("--data-dir", default="data/chips/points")
    parser.add_argument("--out-dir", default="output/experiments")
    parser.add_argument("--summary-dir", default="experiments")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-visuals", type=int, default=8)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--amp", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only")
    parser.add_argument("--skip")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=0.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    runs = selected_runs(args)

    if args.list:
        for run in runs:
            suffix = " ".join(run["args"]) or "(baseline)"
            print(f"{run['name']:18s} {suffix}")
        return

    out_dir = Path(args.out_dir)
    state = load_state(out_dir)

    if args.summarize_only:
        aggregate(runs, args, state)
        return

    if args.dry_run:
        for run in runs:
            run_dir = out_dir / run["name"]
            print(" ".join(training_command(args, run, run_dir)))
        return

    started = time.time()
    for number, run in enumerate(runs, start=1):
        name = run["name"]
        run_dir = out_dir / name
        metrics_path = run_dir / "metrics.json"
        previous = state["runs"].get(name, {})

        if (
            not args.force
            and previous.get("status") == "done"
            and metrics_path.is_file()
        ):
            print(f"[{number}/{len(runs)}] {name}: already done, skipping")
            continue

        if args.max_minutes > 0 and (time.time() - started) / 60.0 >= args.max_minutes:
            print(f"[time] {args.max_minutes:.1f} min reached; stopping")
            break

        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        command = training_command(args, run, run_dir)
        state["runs"][name] = {
            "status": "running",
            "variant": run["args"],
            "started_at": now(),
        }
        save_state(out_dir, state)

        run_started = time.time()
        try:
            exit_code = run_process(command, run_dir / "run.log")
        except KeyboardInterrupt:
            state["runs"][name]["status"] = "interrupted"
            save_state(out_dir, state)
            raise
        elapsed = time.time() - run_started
        completed = exit_code == 0 and metrics_path.is_file()
        state["runs"][name].update(
            {
                "status": "done" if completed else "failed",
                "exit_code": exit_code,
                "elapsed_seconds": elapsed,
                "finished_at": now(),
            }
        )
        save_state(out_dir, state)
        print(
            f"[{number}/{len(runs)}] {name}: "
            f"{'done' if completed else 'FAILED'} in {elapsed:.1f}s",
            flush=True,
        )

    aggregate(runs, args, state)


if __name__ == "__main__":
    main()
