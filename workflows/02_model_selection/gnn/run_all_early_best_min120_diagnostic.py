#!/usr/bin/env python3
"""Evaluate the 120-epoch minimum-training diagnostic across all early-stopped nested-scaling runs."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
GNN_ROOT = ROOT / "results/source_data/model_selection/gnn"
STUDY_ROOT = GNN_ROOT / "training_size_c2_nested_common_val_seed42"
BASE_ROOT = STUDY_ROOT / "runs_nested_8k_to_80k_common_val_seed42"
FIRST_DIAGNOSTIC = STUDY_ROOT / "minimum_epoch_120_diagnostic"
OUTPUT = STUDY_ROOT / "minimum_epoch_120_all_early_best_diagnostic"
WORKER = ROOT / "src/models/gnn_external_validation_worker.py"
GPU_ASSIGNMENT = ["0", "0", "0", "0", "1", "1", "2", "2", "3"]


def label(size: int) -> str:
    return f"{size // 1000}k"


def selected_cells() -> list[tuple[int, int]]:
    cells = []
    for path in BASE_ROOT.glob("runs/C2_nested_train__*/metrics.json"):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if (
            int(metrics["best_epoch"]) < 120
            and int(metrics["epochs_trained"]) <= int(metrics["best_epoch"]) + 30
        ):
            cells.append((int(metrics["train_size"]), int(metrics["seed"])))
    return sorted(cells)


def previous_result(size: int, seed: int) -> Path:
    return (
        FIRST_DIAGNOSTIC
        / "runs"
        / f"C2_min120_diag__{label(size)}__seed{seed}"
        / "metrics.json"
    )


def new_result(size: int, seed: int) -> Path:
    return (
        OUTPUT
        / "runs"
        / f"C2_min120_all__{label(size)}__seed{seed}"
        / "metrics.json"
    )


def prepare(cells: list[tuple[int, int]]) -> list[dict]:
    for name in ("configs", "runs", "logs", "summary"):
        (OUTPUT / name).mkdir(parents=True, exist_ok=True)
    configs = []
    for size, seed in cells:
        if previous_result(size, seed).is_file():
            continue
        parent_id = f"C2_nested_train__{label(size)}__seed{seed}"
        base_path = BASE_ROOT / "configs" / f"{parent_id}.json"
        cfg = json.loads(base_path.read_text(encoding="utf-8"))
        run_id = f"C2_min120_all__{label(size)}__seed{seed}"
        cfg.update(
            {
                "run_id": run_id,
                "minimum_epochs": 120,
                "diagnostic_parent_run_id": parent_id,
                "diagnostic_selection_rule": (
                    "original best_epoch < 120 and original epochs_trained <= best_epoch + 30"
                ),
                "diagnostic_change_only": "minimum_epochs=120",
                "protocol_version": "c2_nested_all_early_best_min120_20260825",
            }
        )
        path = OUTPUT / "configs" / f"{run_id}.json"
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        configs.append(cfg)
    manifest = {
        "selection_rule": "original best_epoch < 120 and epochs_trained <= best_epoch + 30",
        "minimum_epochs": 120,
        "selected_cells": [{"train_size": s, "seed": seed} for s, seed in cells],
        "reused_first_diagnostic": len(cells) - len(configs),
        "new_runs": configs,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return configs


def summarize(cells: list[tuple[int, int]]) -> None:
    rows = []
    for size, seed in cells:
        parent_id = f"C2_nested_train__{label(size)}__seed{seed}"
        old = json.loads(
            (BASE_ROOT / "runs" / parent_id / "metrics.json").read_text(encoding="utf-8")
        )
        source = previous_result(size, seed)
        provenance = "reused_first_six_diagnostic"
        if not source.is_file():
            source = new_result(size, seed)
            provenance = "new_all_early_best_diagnostic"
        new = json.loads(source.read_text(encoding="utf-8"))
        old_mape = float(old["development_validation_mape_percent"])
        new_mape = float(new["development_validation_mape_percent"])
        rows.append(
            {
                "train_size": size,
                "seed": seed,
                "parent_run_id": parent_id,
                "diagnostic_run_id": new["run_id"],
                "diagnostic_provenance": provenance,
                "old_mape_percent": old_mape,
                "new_mape_percent": new_mape,
                "mape_change_percent_points": new_mape - old_mape,
                "old_best_epoch": old["best_epoch"],
                "new_best_epoch": new["best_epoch"],
                "old_epochs_trained": old["epochs_trained"],
                "new_epochs_trained": new["epochs_trained"],
                "old_r2": old["development_validation_r2"],
                "new_r2": new["development_validation_r2"],
                "new_below_5_percent": new_mape < 5.0,
                "new_below_2_percent": new_mape < 2.0,
            }
        )
    summary = OUTPUT / "summary/all_early_best_min120_paired_summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "selection_rule": "original best_epoch < 120 and epochs_trained <= best_epoch + 30",
        "minimum_epochs": 120,
        "n_selected": len(rows),
        "n_below_5_percent": sum(row["new_below_5_percent"] for row in rows),
        "n_below_2_percent": sum(row["new_below_2_percent"] for row in rows),
        "paired_rows": rows,
    }
    (OUTPUT / "summary/all_early_best_min120_paired_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def main() -> None:
    global BASE_ROOT, FIRST_DIAGNOSTIC, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, default=BASE_ROOT)
    parser.add_argument("--first-diagnostic", type=Path, default=FIRST_DIAGNOSTIC)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()

    BASE_ROOT = args.base_root
    FIRST_DIAGNOSTIC = args.first_diagnostic
    OUTPUT = args.output_dir

    cells = selected_cells()
    if len(cells) != 15:
        raise RuntimeError(f"Expected 15 objectively selected cells, found {len(cells)}")
    configs = prepare(cells)
    if len(configs) != len(GPU_ASSIGNMENT):
        raise RuntimeError(
            f"Expected {len(GPU_ASSIGNMENT)} new runs after reuse, found {len(configs)}"
        )
    active = []
    for cfg, gpu in zip(configs, GPU_ASSIGNMENT):
        run_dir = OUTPUT / "runs" / cfg["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = OUTPUT / "logs" / f"{cfg['run_id']}.log"
        log_handle = log_path.open("a", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        command = [
            sys.executable,
            str(WORKER),
            "--config-json",
            str(OUTPUT / "configs" / f"{cfg['run_id']}.json"),
            "--train-indices",
            cfg["train_indices_path"],
            "--output-dir",
            str(run_dir),
            "--device",
            "cuda:0",
        ]
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        active.append((cfg, gpu, proc, log_handle, log_path))
        print(f"started gpu={gpu} {cfg['run_id']}", flush=True)
    while active:
        time.sleep(5)
        remaining = []
        for cfg, gpu, proc, log_handle, log_path in active:
            code = proc.poll()
            if code is None:
                remaining.append((cfg, gpu, proc, log_handle, log_path))
                continue
            log_handle.close()
            metrics = OUTPUT / "runs" / cfg["run_id"] / "metrics.json"
            if code != 0 or not metrics.is_file():
                raise RuntimeError(f"Failed {cfg['run_id']}; see {log_path}")
            score = json.loads(metrics.read_text(encoding="utf-8"))[
                "development_validation_mape_percent"
            ]
            print(f"finished {cfg['run_id']} val_MAPE={score:.6f}%", flush=True)
        active = remaining
        print(f"completed={len(configs)-len(active)}/{len(configs)} active={len(active)}", flush=True)
    summarize(cells)
    print(f"all_early_best_diagnostic_complete={len(cells)} selected, {len(configs)} new", flush=True)


if __name__ == "__main__":
    main()
