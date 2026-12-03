#!/usr/bin/env python3
"""Audit nested-scaling MLP runs near the 200-epoch training cap by extending training to 300 epochs."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
MLP_ROOT = ROOT / "results/source_data/model_selection/mlp"
SEARCH_ROOT = MLP_ROOT / "hyperparameter_selection_80k"
TRAIN_CSV = SEARCH_ROOT / "data/n_train_100k_descriptor_matrix.csv"
SPLIT_FILE = SEARCH_ROOT / "runs_100k_fixed80_20_validation_only/fixed_80k_20k_split_indices.npz"
WORKER = ROOT / "src/models/mlp_validation_worker.py"
BASE = ROOT / "results/source_data/model_selection/nested_scaling/mlp"
OUTPUT = BASE / "diagnostics/epoch300_cap_audit"
FEATURES = "SLE,r_deg,CV_arm,n_leaves,M_AB,IR,D_f,ISC,CAF,tau_mean,f_A"
CANDIDATES = (
    (8, 202603), (16, 202603), (24, 202603), (32, 202603),
    (40, 202601), (40, 202605), (64, 202602), (64, 202604),
    (16, 202601), (16, 202604), (16, 202605),
    (32, 202602), (32, 202605), (40, 202604),
    (56, 202604), (72, 202605),
)
CONFIG = {
    "hidden_dim": 256, "depth": 3, "dropout": 0.0, "lr": 0.0005,
    "batch_size": 256, "weight_decay": 1e-5, "epochs": 300, "patience": 30,
}


def command(size_k: int, seed: int) -> list[str]:
    run_id = f"nested_train__{size_k}k__seed{seed}__epoch300_audit"
    return [
        sys.executable, str(WORKER),
        "--train-csv", str(TRAIN_CSV), "--split-indices", str(SPLIT_FILE),
        "--train-index-file", str(BASE / "nested_indices" / f"nested_train_{size_k}k.npz"),
        "--output", str(OUTPUT / "runs" / f"{run_id}.json"),
        "--checkpoint-output", str(OUTPUT / "checkpoints" / f"{run_id}.pt"),
        "--validation-predictions-output", str(OUTPUT / "predictions" / f"{run_id}.npz"),
        "--experiment-id", run_id, "--dimension", "block_stratified_nested_training_size_epoch300_audit",
        "--value-label", f"{size_k}k", "--features", FEATURES, "--seed", str(seed),
        "--hidden-dim", str(CONFIG["hidden_dim"]), "--depth", str(CONFIG["depth"]),
        "--dropout", str(CONFIG["dropout"]), "--lr", str(CONFIG["lr"]),
        "--batch-size", str(CONFIG["batch_size"]), "--weight-decay", str(CONFIG["weight_decay"]),
        "--epochs", str(CONFIG["epochs"]), "--patience", str(CONFIG["patience"]), "--device", "cuda:0",
    ]


def run_all() -> None:
    for name in ("runs", "checkpoints", "predictions", "logs"):
        (OUTPUT / name).mkdir(parents=True, exist_ok=True)
    def result_path(case: tuple[int, int]) -> Path:
        size_k, seed = case
        return OUTPUT / "runs" / f"nested_train__{size_k}k__seed{seed}__epoch300_audit.json"

    completed_before = sum(result_path(case).exists() for case in CANDIDATES)
    pending = deque(case for case in CANDIDATES if not result_path(case).exists())
    slots = [str(gpu) for gpu in range(4) for _ in range(2)]
    active: list[dict] = []
    failures = []
    while pending or active:
        used = [item["gpu"] for item in active]
        available = list(slots)
        for gpu in used:
            available.remove(gpu)
        while pending and available:
            size_k, seed = pending.popleft()
            gpu = available.pop(0)
            run_id = f"nested_train__{size_k}k__seed{seed}__epoch300_audit"
            log = (OUTPUT / "logs" / f"{run_id}.log").open("w", encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            proc = subprocess.Popen(command(size_k, seed), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            active.append({"size_k": size_k, "seed": seed, "gpu": gpu, "proc": proc, "log": log})
            print(f"started gpu={gpu} {run_id}", flush=True)
        time.sleep(3)
        remaining = []
        for item in active:
            code = item["proc"].poll()
            if code is None:
                remaining.append(item)
                continue
            item["log"].close()
            if code:
                failures.append({"size_k": item["size_k"], "seed": item["seed"], "exit_code": code})
            else:
                print(f"finished {item['size_k']}k seed{item['seed']}", flush=True)
        active = remaining
        status = {
            "total": len(CANDIDATES),
            "completed": completed_before + (len(CANDIDATES) - completed_before - len(pending) - len(active) - len(failures)),
            "pending": len(pending), "active": len(active), "failures": failures,
            "updated_at": time.strftime("%F %T"),
        }
        (OUTPUT / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(f"MLP epoch-300 audit failures: {failures}")


def evaluate() -> None:
    import pandas as pd
    import torch

    sys.path.insert(0, str(ROOT))
    from src.models.mlp_validation_worker import MLP

    test = pd.read_csv(MLP_ROOT / "final_test_evaluation/test_descriptor_matrix.csv")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    original = {
        (int(row["train_size_k"]), int(row["seed"])): float(row["evaluation_mape_percent"])
        for row in csv.DictReader(
            (BASE / "development_evaluation_seed42/nested_training_size_seed42_per_seed.csv").open(encoding="utf-8")
        )
    }
    rows = []
    for size_k, seed in CANDIDATES:
        run_id = f"nested_train__{size_k}k__seed{seed}__epoch300_audit"
        payload = torch.load(OUTPUT / "checkpoints" / f"{run_id}.pt", map_location="cpu", weights_only=False)
        features = list(payload["features"])
        x = test[features].to_numpy(np.float32)
        x = (x - np.asarray(payload["scaler_mean"], np.float32)) / np.asarray(payload["scaler_scale"], np.float32)
        true_log = test["log10_chiN_star"].to_numpy(np.float32)
        model = MLP(len(features), int(payload["hidden_dim"]), int(payload["depth"]), float(payload["dropout"]))
        model.load_state_dict(payload["model_state_dict"])
        model.to(device).eval()
        with torch.no_grad():
            pred_log = model(torch.from_numpy(x).to(device)).cpu().numpy().ravel()
        true, pred = 10.0 ** true_log, 10.0 ** pred_log
        mape = float(np.mean(np.abs(pred - true) / np.clip(np.abs(true), 1e-12, None)) * 100.0)
        metrics = json.loads((OUTPUT / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))
        rows.append({
            "train_size_k": size_k, "seed": seed,
            "original_mape_percent": original[size_k, seed], "epoch300_mape_percent": mape,
            "mape_change_percent_point": mape - original[size_k, seed],
            "epochs_ran": metrics["epochs_ran"], "best_epoch": metrics["best_epoch"],
        })
    with (OUTPUT / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if not args.evaluate_only:
        run_all()
    evaluate()


if __name__ == "__main__":
    main()
