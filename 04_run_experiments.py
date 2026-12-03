#!/usr/bin/env python3
"""Run the downstream hyperparameter experiments with resumable orchestration.

Stages
------
1. Pretrain a full-size two-stream MAE once (20 epochs by default, resumable).
2. Run ten downstream LoRA/decoder configurations (10 epochs x 200 steps each).
3. Aggregate metrics, confusion matrices, figures, and a Markdown summary.

Interruption behaviour
----------------------
Completed downstream runs are skipped.  An incomplete/failed/interrupted run
is deleted and retrained from the beginning, including an interruption during
test/prediction.  The MAE is the exception: it can resume from ``last.pt``.

All heavy per-run artifacts live under ``output/experiments`` (gitignored).
Small report artifacts are written to ``experiments/`` (trackable).

Examples
--------
    # quick smoke test using an existing encoder
    uv run python 04_run_experiments.py --smoke --skip-pretrain \
        --encoder output/mae_cpu/encoder.pt \
        --device cpu --amp off --num-workers 0

    # cloud run
    uv run python 04_run_experiments.py --pretrain --mae-epochs 20 --max-minutes 120
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
PYTHON = sys.executable
MAE_SCRIPT = ROOT / "02_train_mae.py"
DOWNSTREAM_SCRIPT = ROOT / "03_train_downstream.py"

RUNS: list[dict[str, Any]] = [
    {"name": "baseline", "args": []},
    {"name": "init_xavier", "args": ["--init", "xavier"]},
    {"name": "init_kaiming", "args": ["--init", "kaiming"]},
    {"name": "lr_1e-4", "args": ["--lr", "1e-4", "--lora-lr", "1e-4"]},
    {"name": "sched_step", "args": ["--scheduler", "step"]},
    {"name": "opt_adam", "args": ["--optimizer", "adam"]},
    {"name": "opt_rmsprop", "args": ["--optimizer", "rmsprop", "--momentum", "0.9"]},
    {
        "name": "momentum_0.99",
        "args": ["--optimizer", "rmsprop", "--momentum", "0.99"],
    },
    {"name": "reg_dropout_0.2", "args": ["--dropout", "0.2"]},
    {"name": "reg_wd_0.1", "args": ["--weight-decay", "0.1"]},
]

AXES: dict[str, list[str]] = {
    "initialization": ["baseline", "init_xavier", "init_kaiming"],
    "learning_rate": ["baseline", "lr_1e-4"],
    "schedule": ["baseline", "sched_step"],
    "optimizer": ["baseline", "opt_adam", "opt_rmsprop"],
    "momentum": ["opt_rmsprop", "momentum_0.99"],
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


def command_text(command: list[str]) -> str:
    return " ".join(command)


def run_process(command: list[str], log_path: Path) -> int:
    """Run a child, stream its log to stdout, and kill its process group on Ctrl-C."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] {command_text(command)}")
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n\n===== {now()} =====\n{command_text(command)}\n")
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
        return {"encoder": None, "pretrain": {}, "runs": {}}
    data.setdefault("encoder", None)
    data.setdefault("pretrain", {})
    data.setdefault("runs", {})
    return data


def save_state(out_dir: Path, state: dict[str, Any]) -> None:
    write_json(state_path(out_dir), state)


# ---------------------------------------------------------------------------
# Pretraining stage
# ---------------------------------------------------------------------------


def pretrain_command(args: argparse.Namespace, resume: bool) -> list[str]:
    command = [
        PYTHON,
        str(MAE_SCRIPT),
        "--num-chips",
        str(args.mae_num_chips),
        "--epochs",
        str(args.mae_epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--amp",
        args.amp,
        "--device",
        args.device,
        "--out-dir",
        str(Path(args.mae_out)),
        "--num-visuals",
        "5",
    ]
    if resume:
        command.extend(["--resume", str(Path(args.mae_out) / "last.pt")])
    return command


def ensure_pretrained(args: argparse.Namespace, state: dict[str, Any]) -> Path:
    mae_out = Path(args.mae_out)
    expected_encoder = mae_out / "encoder.pt"
    encoder = Path(args.encoder)

    if args.skip_pretrain:
        if not encoder.is_file():
            raise SystemExit(
                f"--skip-pretrain was set but encoder not found: {encoder}"
            )
        state["pretrain"] = {
            "status": "skipped",
            "encoder": str(encoder),
            "finished_at": now(),
        }
        print(f"[pretrain] skipped; using {encoder}")
        return encoder

    if encoder.is_file() and not args.force_pretrain:
        state["pretrain"] = {
            "status": "done",
            "encoder": str(encoder),
            "finished_at": now(),
        }
        print(f"[pretrain] encoder exists; skipping: {encoder}")
        return encoder

    if encoder != expected_encoder:
        raise SystemExit(
            "pretraining writes "
            f"{expected_encoder}; pass --skip-pretrain to use --encoder {encoder}"
        )

    if args.force_pretrain or args.pretrain_restart:
        shutil.rmtree(mae_out, ignore_errors=True)

    mae_out.mkdir(parents=True, exist_ok=True)
    resume = (mae_out / "last.pt").is_file() and not args.pretrain_restart
    if resume:
        print(f"[pretrain] resuming from {mae_out / 'last.pt'}")
    else:
        print(f"[pretrain] starting full-size MAE for {args.mae_epochs} epochs")

    state["pretrain"] = {
        "status": "running",
        "encoder": str(expected_encoder),
        "epochs": args.mae_epochs,
        "started_at": now(),
    }
    save_state(Path(args.out_dir), state)

    command = pretrain_command(args, resume)
    code = run_process(command, mae_out / "pretrain.log")
    if code != 0:
        state["pretrain"] = {
            **state["pretrain"],
            "status": "failed",
            "exit_code": code,
            "finished_at": now(),
        }
        save_state(Path(args.out_dir), state)
        raise SystemExit(f"MAE pretraining failed with exit code {code}")

    if not expected_encoder.is_file():
        state["pretrain"] = {
            **state["pretrain"],
            "status": "failed",
            "reason": "encoder.pt was not produced",
            "finished_at": now(),
        }
        save_state(Path(args.out_dir), state)
        raise SystemExit(
            f"MAE finished but {expected_encoder} was not produced; "
            "check the pretrain log"
        )

    state["pretrain"] = {
        **state["pretrain"],
        "status": "done",
        "encoder": str(expected_encoder),
        "finished_at": now(),
    }
    save_state(Path(args.out_dir), state)
    print(f"[pretrain] done: {expected_encoder}")
    return expected_encoder


# ---------------------------------------------------------------------------
# Downstream stage
# ---------------------------------------------------------------------------


def downstream_command(
    args: argparse.Namespace,
    encoder: Path,
    run_dir: Path,
    variant: list[str],
) -> list[str]:
    command = [
        PYTHON,
        str(DOWNSTREAM_SCRIPT),
        "--encoder",
        str(encoder),
        "--out-dir",
        str(run_dir),
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--max-steps",
        str(args.max_steps),
        "--val-every",
        str(args.val_every),
        "--max-eval-steps",
        str(args.max_eval_steps),
        "--patience",
        str(args.patience),
        "--num-visuals",
        str(args.num_visuals),
        "--amp",
        args.amp,
        "--device",
        args.device,
    ]
    command.extend(variant)
    return command


def run_downstreams(
    args: argparse.Namespace,
    state: dict[str, Any],
    encoder: Path,
    runs: list[dict[str, Any]],
) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    pending: list[str] = []

    for run in runs:
        name = run["name"]
        run_dir = out_dir / name
        metrics_path = run_dir / "metrics.json"
        previous = state["runs"].get(name, {})

        if metrics_path.is_file() and not args.force:
            if previous.get("status") != "done":
                state["runs"][name] = {
                    **previous,
                    "status": "done",
                    "finished_at": previous.get("finished_at", now()),
                }
                save_state(out_dir, state)
            print(f"[skip] {name}: already complete")
            continue

        if args.force:
            shutil.rmtree(run_dir, ignore_errors=True)
        elif run_dir.exists():
            # Any non-complete run is restarted from the beginning.
            shutil.rmtree(run_dir, ignore_errors=True)

        if args.dry_run:
            print(f"[dry-run] {command_text(downstream_command(args, encoder, run_dir, run['args']))}")
            continue

        elapsed_minutes = (time.monotonic() - started) / 60.0
        if elapsed_minutes >= args.max_minutes:
            pending.append(name)
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        state["runs"][name] = {
            "status": "running",
            "variant": run["args"],
            "started_at": now(),
            "elapsed_seconds": 0.0,
        }
        save_state(out_dir, state)
        run_started = time.monotonic()
        command = downstream_command(args, encoder, run_dir, run["args"])
        try:
            code = run_process(command, run_dir / "run.log")
        except KeyboardInterrupt:
            state["runs"][name] = {
                **state["runs"][name],
                "status": "interrupted",
                "elapsed_seconds": round(time.monotonic() - run_started, 2),
                "finished_at": now(),
            }
            save_state(out_dir, state)
            print("[interrupt] downstream run marked interrupted; it will restart next time")
            raise
        elapsed = round(time.monotonic() - run_started, 2)

        if code == 0 and metrics_path.is_file():
            state["runs"][name] = {
                **state["runs"][name],
                "status": "done",
                "exit_code": 0,
                "elapsed_seconds": elapsed,
                "finished_at": now(),
            }
            save_state(out_dir, state)
            print(f"[done] {name} in {elapsed / 60:.1f} min")
            write_report(args, state, runs, figures=False)
        else:
            state["runs"][name] = {
                **state["runs"][name],
                "status": "failed",
                "exit_code": code,
                "elapsed_seconds": elapsed,
                "finished_at": now(),
            }
            save_state(out_dir, state)
            print(f"[failed] {name} (exit {code}); rerun to restart it from scratch")
            return

    for run in runs:
        if run["name"] not in state["runs"]:
            pending.append(run["name"])
        elif state["runs"][run["name"]].get("status") != "done":
            if run["name"] not in pending:
                pending.append(run["name"])

    if pending:
        print("[pending] " + ", ".join(pending))
    write_report(args, state, runs, figures=True)


# ---------------------------------------------------------------------------
# Aggregation / figures
# ---------------------------------------------------------------------------


def confusion(matrix_stats: dict[str, Any]) -> list[list[int]]:
    return [
        [int(matrix_stats["tn"]), int(matrix_stats["fp"])],
        [int(matrix_stats["fn"]), int(matrix_stats["tp"])],
    ]


def run_record(
    name: str,
    variant: list[str],
    metrics: dict[str, Any],
    state_entry: dict[str, Any],
    metrics_path: Path,
) -> dict[str, Any]:
    return {
        "name": name,
        "variant": variant,
        "config": metrics.get("config", {}),
        "trainable_parameters": metrics.get("trainable_parameters"),
        "total_parameters": metrics.get("total_parameters"),
        "best_f1": metrics.get("best_f1"),
        "best_loss": metrics.get("best_loss"),
        "val": metrics.get("val", {}),
        "test": metrics.get("test", {}),
        "confusion_matrix": {
            split: {
                level: confusion(metrics.get(split, {}).get(level, {}))
                for level in ("sample", "chip")
            }
            for split in ("val", "test")
        },
        "history": metrics.get("history", []),
        "visuals": metrics.get("visuals", []),
        "metrics_path": str(metrics_path),
        "peak_memory_gb": metrics.get("peak_memory_gb"),
        "elapsed_seconds": state_entry.get("elapsed_seconds", 0.0),
        "status": "done",
    }


def collect_runs(
    args: argparse.Namespace,
    state: dict[str, Any],
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    done: dict[str, Any] = {}
    for run in runs:
        name = run["name"]
        metrics_path = out_dir / name / "metrics.json"
        metrics = read_json(metrics_path)
        if metrics is None:
            continue
        done[name] = run_record(
            name,
            run["args"],
            metrics,
            state["runs"].get(name, {}),
            metrics_path,
        )

    if not done:
        best_name = None
        best = None
    else:
        best_name = max(
            done,
            key=lambda name: (
                done[name]["test"].get("sample", {}).get("f1", -1.0),
                -done[name]["test"].get("loss", 1e9),
            ),
        )
        best = done[best_name]

    pending = [
        run["name"]
        for run in runs
        if run["name"] not in done
    ]
    axes_present = {
        axis: [name for name in names if name in done]
        for axis, names in AXES.items()
    }
    return {
        "encoder": str(Path(args.encoder)),
        "pretrain": state.get("pretrain", {}),
        "generated_at": now(),
        "runs": done,
        "best_run": best_name,
        "best": best,
        "axes": axes_present,
        "pending": pending,
    }


def write_results_csv(summary: dict[str, Any], path: Path) -> None:
    fields = [
        "run",
        "init",
        "lr",
        "lora_lr",
        "scheduler",
        "optimizer",
        "momentum",
        "weight_decay",
        "dropout",
        "val_sample_f1",
        "test_sample_f1",
        "test_sample_accuracy",
        "test_sample_precision",
        "test_sample_recall",
        "test_sample_balanced_accuracy",
        "test_chip_f1",
        "elapsed_seconds",
        "peak_memory_gb",
    ]
    rows: list[dict[str, Any]] = []
    for name, record in summary["runs"].items():
        config = record["config"]
        row = {
            "run": name,
            "init": config.get("init"),
            "lr": config.get("lr"),
            "lora_lr": config.get("lora_lr"),
            "scheduler": config.get("scheduler"),
            "optimizer": config.get("optimizer"),
            "momentum": config.get("momentum"),
            "weight_decay": config.get("weight_decay"),
            "dropout": config.get("dropout"),
            "val_sample_f1": record["val"].get("sample", {}).get("f1"),
            "test_sample_f1": record["test"].get("sample", {}).get("f1"),
            "test_sample_accuracy": record["test"].get("sample", {}).get("accuracy"),
            "test_sample_precision": record["test"].get("sample", {}).get("precision"),
            "test_sample_recall": record["test"].get("sample", {}).get("recall"),
            "test_sample_balanced_accuracy": record["test"]
            .get("sample", {})
            .get("balanced_accuracy"),
            "test_chip_f1": record["test"].get("chip", {}).get("f1"),
            "elapsed_seconds": record.get("elapsed_seconds"),
            "peak_memory_gb": record.get("peak_memory_gb"),
        }
        rows.append(row)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_summary_md(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Downstream hyperparameter experiments",
        "",
        f"Generated: {summary['generated_at']}",
        f"Encoder: `{summary['encoder']}`",
        f"Best run: **{summary['best_run']}**",
        "",
        "| Run | Init | LR | Scheduler | Optimizer | Momentum | WD | Dropout | Val F1 | Test F1 | Test Acc | Time (min) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, record in summary["runs"].items():
        c = record["config"]
        val_f1 = record["val"].get("sample", {}).get("f1", 0.0)
        test = record["test"].get("sample", {})
        lines.append(
            "| {name} | {init} | {lr} | {sched} | {opt} | {mom} | {wd} | {drop} | "
            "{val:.4f} | {test:.4f} | {acc:.4f} | {time:.1f} |".format(
                name=name,
                init=c.get("init"),
                lr=c.get("lr"),
                sched=c.get("scheduler"),
                opt=c.get("optimizer"),
                mom=c.get("momentum"),
                wd=c.get("weight_decay"),
                drop=c.get("dropout"),
                val=val_f1 if val_f1 is not None else 0.0,
                test=test.get("f1", 0.0),
                acc=test.get("accuracy", 0.0),
                time=record.get("elapsed_seconds", 0.0) / 60.0,
            )
        )
    lines.extend(
        [
            "",
            "## Axes",
            "",
        ]
    )
    for axis, names in summary["axes"].items():
        lines.append(f"- **{axis}**: {', '.join(names)}")
    lines.extend(
        [
            "",
            "## Figures",
            "",
            "- `figures/pretrain_curves.png`",
            "- `figures/test_f1_by_run.png`",
            "- `figures/val_curves.png`",
            "- `figures/axis_effects.png`",
            "- `figures/best_confusion_matrix.png`",
            "- `figures/best_segmentations.png`",
            "",
            "## Pending",
            "",
            ", ".join(summary["pending"]) if summary["pending"] else "None.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_pretrain(args: argparse.Namespace, summary_dir: Path) -> None:
    metrics = read_json(Path(args.mae_out) / "metrics.json")
    if metrics is None:
        return
    history = metrics.get("history", [])
    if not history:
        return
    epochs = [int(float(row["epoch"])) for row in history]
    train = [float(row["train_loss"]) for row in history]
    val = [float(row["val_loss"]) for row in history]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, train, marker="o", label="train loss")
    ax.plot(epochs, val, marker="s", label="val loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized loss")
    ax.set_title("Full-size MAE pretraining")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(summary_dir / "figures" / "pretrain_curves.png", dpi=140)
    plt.close(fig)


def plot_test_f1(summary: dict[str, Any], summary_dir: Path) -> None:
    runs = summary["runs"]
    if not runs:
        return
    names = sorted(
        runs,
        key=lambda name: runs[name]["test"].get("sample", {}).get("f1", 0.0),
    )
    values = [runs[name]["test"].get("sample", {}).get("f1", 0.0) for name in names]
    colors = ["#4C72B0" if name != "baseline" else "#999999" for name in names]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(value + 0.002, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center")
    ax.set_xlabel("Test sample F1")
    ax.set_title("Downstream test F1 by run")
    ax.set_xlim(0, max(values + [0.1]) + 0.05)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(summary_dir / "figures" / "test_f1_by_run.png", dpi=140)
    plt.close(fig)


def plot_val_curves(summary: dict[str, Any], summary_dir: Path) -> None:
    runs = summary["runs"]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for name, record in sorted(runs.items()):
        history = record.get("history", [])
        if not history:
            continue
        epochs = [int(float(row["epoch"])) for row in history]
        values = [float(row.get("val_sample_f1", 0.0)) for row in history]
        ax.plot(epochs, values, marker="o", linewidth=1.4, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation sample F1")
    ax.set_title("Validation F1 curves")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(summary_dir / "figures" / "val_curves.png", dpi=140)
    plt.close(fig)


def plot_axis_effects(summary: dict[str, Any], summary_dir: Path) -> None:
    axes = {axis: names for axis, names in summary["axes"].items() if names}
    if not axes:
        return
    fig, grid = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (axis, names) in zip(grid.flat, axes.items()):
        values = [
            summary["runs"][name]["test"].get("sample", {}).get("f1", 0.0)
            for name in names
        ]
        colors = ["#999999" if name == "baseline" else "#4C72B0" for name in names]
        ax.bar(range(len(names)), values, color=colors)
        ax.set_xticks(range(len(names)), [name.replace("_", "\n") for name in names], fontsize=8)
        ax.set_title(axis.replace("_", " ").title())
        ax.set_ylabel("Test sample F1")
        ax.set_ylim(0, max(values + [0.1]) + 0.05)
        ax.grid(axis="y", alpha=0.3)
    for ax in list(grid.flat)[len(axes):]:
        ax.axis("off")
    fig.suptitle("Test F1 by hyperparameter axis", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(summary_dir / "figures" / "axis_effects.png", dpi=140)
    plt.close(fig)


def plot_best_confusion(summary: dict[str, Any], summary_dir: Path) -> None:
    best = summary.get("best")
    if not best:
        return
    matrix = np.asarray(best["confusion_matrix"]["test"]["sample"], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                f"{labels[row][col]}\n{matrix[row, col]}",
                ha="center",
                va="center",
                color="black",
                fontsize=11,
            )
    ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], ["True 0", "True 1"])
    metrics = best["test"]["sample"]
    ax.set_title(
        f"Best run: {summary['best_run']}\n"
        f"F1={metrics['f1']:.3f}, acc={metrics['accuracy']:.3f}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(summary_dir / "figures" / "best_confusion_matrix.png", dpi=140)
    plt.close(fig)


def plot_best_segmentations(summary: dict[str, Any], summary_dir: Path) -> None:
    best = summary.get("best")
    if not best:
        return
    paths = [Path(path) for path in best.get("visuals", []) if Path(path).is_file()]
    if not paths:
        return
    paths = paths[:5]
    rows, cols = 3, 2
    fig, axes = plt.subplots(rows, cols, figsize=(14, 18))
    for ax, path in zip(axes.flat, paths):
        ax.imshow(plt.imread(path))
        ax.axis("off")
    for ax in list(axes.flat)[len(paths):]:
        ax.axis("off")
    fig.suptitle(f"Best run: {summary['best_run']} — test segmentations", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(summary_dir / "figures" / "best_segmentations.png", dpi=140)
    plt.close(fig)


def write_report(
    args: argparse.Namespace,
    state: dict[str, Any],
    runs: list[dict[str, Any]],
    figures: bool,
) -> None:
    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "figures").mkdir(parents=True, exist_ok=True)

    pretrain_metrics = read_json(Path(args.mae_out) / "metrics.json")
    if pretrain_metrics is not None and not args.skip_pretrain:
        write_json(summary_dir / "pretrain.json", pretrain_metrics)

    summary = collect_runs(args, state, runs)
    write_json(summary_dir / "summary.json", summary)
    write_results_csv(summary, summary_dir / "results.csv")
    write_summary_md(summary, summary_dir / "summary.md")

    if not figures:
        return
    plot_pretrain(args, summary_dir)
    plot_test_f1(summary, summary_dir)
    plot_val_curves(summary, summary_dir)
    plot_axis_effects(summary, summary_dir)
    plot_best_confusion(summary, summary_dir)
    plot_best_segmentations(summary, summary_dir)
    if summary["best_run"]:
        best = summary["best"]
        test = best["test"].get("sample", {})
        print(
            f"[summary] best={summary['best_run']} "
            f"test_sample_f1={test.get('f1', 0.0):.4f} "
            f"test_sample_acc={test.get('accuracy', 0.0):.4f}"
        )
    print(f"[summary] {summary_dir / 'summary.json'}")
    print(f"[summary] {summary_dir / 'summary.md'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run full MAE pretraining and downstream hyperparameter experiments."
    )
    parser.add_argument("--encoder", default="output/mae/encoder.pt")
    parser.add_argument("--mae-out", default="output/mae")
    parser.add_argument("--out-dir", default="output/experiments")
    parser.add_argument("--summary-dir", default="experiments")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--mae-epochs", type=int, default=20)
    parser.add_argument(
        "--mae-num-chips",
        type=int,
        default=0,
        help="0 = all chips for full pretraining; positive only for smoke tests",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--max-eval-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--num-visuals", type=int, default=5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=120.0,
        help="wall-clock budget for the downstream suite (pretraining excluded)",
    )

    parser.add_argument("--amp", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")

    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument(
        "--pretrain",
        action="store_true",
        help="ensure the full-size MAE pretraining ran (default behaviour)",
    )
    parser.add_argument("--force-pretrain", action="store_true")
    parser.add_argument("--pretrain-restart", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only")
    parser.add_argument("--skip")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.smoke:
        args.out_dir = "output/experiments_smoke"
        args.summary_dir = "output/experiments_smoke_summary"
        args.epochs = 1
        args.max_steps = 1
        args.val_every = 1
        args.max_eval_steps = 1
        args.patience = 1
        args.max_minutes = 20.0
        args.skip_pretrain = True

    if args.pretrain and args.skip_pretrain:
        raise SystemExit("--pretrain and --skip-pretrain cannot be used together")
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    if args.mae_epochs < 1:
        raise SystemExit("--mae-epochs must be at least 1")
    if args.mae_num_chips < 0:
        raise SystemExit("--mae-num-chips must be non-negative")
    if args.batch_size < 1 or args.num_workers < 0:
        raise SystemExit("--batch-size must be positive and --num-workers non-negative")
    if args.max_steps < 0 or args.max_eval_steps < 0:
        raise SystemExit("--max-steps and --max-eval-steps must be non-negative")
    if args.val_every < 1:
        raise SystemExit("--val-every must be at least 1")
    if args.patience < 0 or args.num_visuals < 0:
        raise SystemExit("--patience and --num-visuals must be non-negative")
    if args.max_minutes <= 0:
        raise SystemExit("--max-minutes must be positive")

    runs = selected_runs(args)

    if args.list:
        for run in runs:
            print(f"{run['name']}: {' '.join(run['args'])}")
        return

    out_dir = Path(args.out_dir)
    summary_dir = Path(args.summary_dir)
    if args.force:
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(summary_dir, ignore_errors=True)

    state = load_state(out_dir)
    if state.get("encoder") is None:
        state["encoder"] = args.encoder
    if state["encoder"] != args.encoder and not args.force:
        raise SystemExit(
            f"state encoder {state['encoder']} != {args.encoder}; "
            "use --force or a different --out-dir"
        )

    if args.summarize_only:
        write_report(args, state, runs, figures=True)
        return

    if not args.dry_run:
        pretrain_state = ensure_pretrained(args, state)
        state["encoder"] = str(pretrain_state)
        save_state(out_dir, state)
    else:
        pretrain_state = Path(args.encoder)

    if args.dry_run:
        if not Path(args.encoder).is_file():
            resume = (
                (Path(args.mae_out) / "last.pt").is_file()
                and not args.pretrain_restart
            )
            print(f"[dry-run] {command_text(pretrain_command(args, resume))}")
        for run in runs:
            print(
                "[dry-run] "
                + command_text(
                    downstream_command(
                        args,
                        Path(args.encoder),
                        out_dir / run["name"],
                        run["args"],
                    )
                )
            )
        return

    run_downstreams(args, state, Path(args.encoder), runs)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[interrupt] stopped; rerun to resume pretraining or restart pending runs")
        sys.exit(130)
