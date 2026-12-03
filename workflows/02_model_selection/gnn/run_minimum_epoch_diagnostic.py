#!/usr/bin/env python3
"""Rerun six early-stopped nested-scaling GNN runs with a 120-epoch minimum training floor."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
GNN_ROOT = ROOT / "results/source_data/model_selection/gnn"
STUDY_ROOT = GNN_ROOT / "training_size_c2_nested_common_val_seed42"
BASE_ROOT = STUDY_ROOT / "runs_nested_8k_to_80k_common_val_seed42"
OUTPUT = STUDY_ROOT / "minimum_epoch_120_diagnostic"
WORKER = ROOT / "src/models/gnn_external_validation_worker.py"
CELLS = [
    (24_000, 202601),
    (24_000, 202604),
    (40_000, 202603),
    (40_000, 202604),
    (64_000, 202601),
    (64_000, 202604),
]


def label(size: int) -> str:
    return f"{size // 1000}k"


def prepare() -> list[dict]:
    for name in ("configs", "runs", "logs", "summary"):
        (OUTPUT / name).mkdir(parents=True, exist_ok=True)
    configs = []
    for size, seed in CELLS:
        old_id = f"C2_nested_train__{label(size)}__seed{seed}"
        base_path = BASE_ROOT / "configs" / f"{old_id}.json"
        cfg = json.loads(base_path.read_text(encoding="utf-8"))
        run_id = f"C2_min120_diag__{label(size)}__seed{seed}"
        cfg.update(
            {
                "run_id": run_id,
                "minimum_epochs": 120,
                "diagnostic_parent_run_id": old_id,
                "diagnostic_change_only": "minimum_epochs=120",
                "protocol_version": "c2_nested_minimum_epoch_120_diagnostic_20260825",
            }
        )
        path = OUTPUT / "configs" / f"{run_id}.json"
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        configs.append(cfg)
    (OUTPUT / "manifest.json").write_text(
        json.dumps(configs, indent=2), encoding="utf-8"
    )
    return configs


def summarize(configs: list[dict]) -> None:
    rows = []
    for cfg in configs:
        old = json.loads(
            (
                BASE_ROOT
                / "runs"
                / cfg["diagnostic_parent_run_id"]
                / "metrics.json"
            ).read_text(encoding="utf-8")
        )
        new = json.loads(
            (OUTPUT / "runs" / cfg["run_id"] / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        old_mape = float(old["development_validation_mape_percent"])
        new_mape = float(new["development_validation_mape_percent"])
        rows.append(
            {
                "train_size": cfg["train_size"],
                "seed": cfg["seed"],
                "parent_run_id": cfg["diagnostic_parent_run_id"],
                "diagnostic_run_id": cfg["run_id"],
                "old_mape_percent": old_mape,
                "new_mape_percent": new_mape,
                "absolute_mape_change_percent_points": new_mape - old_mape,
                "old_best_epoch": old["best_epoch"],
                "new_best_epoch": new["best_epoch"],
                "old_epochs_trained": old["epochs_trained"],
                "new_epochs_trained": new["epochs_trained"],
                "old_r2": old["development_validation_r2"],
                "new_r2": new["development_validation_r2"],
                "recovered_below_5_percent": new_mape < 5.0,
                "recovered_into_low_error_band": new_mape < 2.0,
            }
        )
    path = OUTPUT / "summary" / "minimum_epoch_120_paired_diagnostic.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    recovered_5 = sum(row["recovered_below_5_percent"] for row in rows)
    recovered_2 = sum(row["recovered_into_low_error_band"] for row in rows)
    payload = {
        "diagnostic_change_only": "minimum_epochs=120",
        "n_runs": len(rows),
        "recovered_below_5_percent": recovered_5,
        "recovered_into_low_error_band": recovered_2,
        "all_other_training_and_data_settings_frozen": True,
        "paired_rows": rows,
    }
    (OUTPUT / "summary" / "minimum_epoch_120_paired_diagnostic.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="2,3")
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument("--max-retries", type=int, default=1)
    args = parser.parse_args()
    gpus = [item.strip() for item in args.gpus.split(",") if item.strip()]
    if not gpus or args.slots_per_gpu < 1:
        raise ValueError("At least one GPU and one slot per GPU are required")
    configs = prepare()
    pending = list(configs)
    active: list[dict] = []
    retries: dict[str, int] = defaultdict(int)
    total = len(configs)

    while pending or active:
        occupied = defaultdict(int)
        for item in active:
            occupied[item["gpu"]] += 1
        for gpu in gpus:
            while pending and occupied[gpu] < args.slots_per_gpu:
                cfg = pending.pop(0)
                run_dir = OUTPUT / "runs" / cfg["run_id"]
                metrics = run_dir / "metrics.json"
                if metrics.is_file():
                    print(f"reuse {cfg['run_id']}", flush=True)
                    continue
                run_dir.mkdir(parents=True, exist_ok=True)
                config_path = OUTPUT / "configs" / f"{cfg['run_id']}.json"
                log_path = OUTPUT / "logs" / f"{cfg['run_id']}.log"
                log_handle = log_path.open("a", encoding="utf-8")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = gpu
                command = [
                    sys.executable,
                    str(WORKER),
                    "--config-json",
                    str(config_path),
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
                active.append(
                    {
                        "cfg": cfg,
                        "gpu": gpu,
                        "proc": proc,
                        "log": log_handle,
                        "log_path": log_path,
                    }
                )
                occupied[gpu] += 1
                print(f"started gpu={gpu} {cfg['run_id']}", flush=True)
        time.sleep(5)
        remaining = []
        for item in active:
            code = item["proc"].poll()
            if code is None:
                remaining.append(item)
                continue
            item["log"].close()
            cfg = item["cfg"]
            metrics = OUTPUT / "runs" / cfg["run_id"] / "metrics.json"
            if code == 0 and metrics.is_file():
                score = json.loads(metrics.read_text(encoding="utf-8"))[
                    "development_validation_mape_percent"
                ]
                print(f"finished {cfg['run_id']} val_MAPE={score:.6f}%", flush=True)
            elif retries[cfg["run_id"]] < args.max_retries:
                retries[cfg["run_id"]] += 1
                pending.append(cfg)
                print(f"retry={retries[cfg['run_id']]} {cfg['run_id']}", flush=True)
            else:
                raise RuntimeError(f"Failed: {cfg['run_id']}; see {item['log_path']}")
        active = remaining
        completed = total - len(pending) - len(active)
        print(f"completed={completed}/{total} active={len(active)}", flush=True)
    summarize(configs)
    print(f"diagnostic_complete={total}", flush=True)


if __name__ == "__main__":
    main()
