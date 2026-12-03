#!/usr/bin/env python3
"""Train the selected descriptor MLP across nested training subsets from 8,000 to 72,000 samples."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
MLP_ROOT = ROOT / "results/source_data/model_selection/mlp"
STUDY_ROOT = MLP_ROOT / "training_size_nested_80k_common_val_seed42"
SEARCH_ROOT = MLP_ROOT / "hyperparameter_selection_80k"
SOURCE_ROOT = SEARCH_ROOT / "runs_100k_fixed80_20_validation_only"
TRAIN_CSV = SEARCH_ROOT / "data/n_train_100k_descriptor_matrix.csv"
SPLIT_FILE = SOURCE_ROOT / "fixed_80k_20k_split_indices.npz"
WORKER = ROOT / "src/models/mlp_validation_worker.py"
RUN_ROOT = STUDY_ROOT / "runs_nested_8k_to_72k"
INDEX_DIR = STUDY_ROOT / "nested_indices_8k_steps"
SEEDS = (202601, 202602, 202603, 202604, 202605)
TRAIN_SIZES = tuple(range(8_000, 72_001, 8_000))
FEATURES = "SLE,r_deg,CV_arm,n_leaves,M_AB,IR,D_f,ISC,CAF,tau_mean,f_A"
CONFIG = {
    "batch_size": 256,
    "lr": 0.0005,
    "hidden_dim": 256,
    "depth": 3,
    "dropout": 0.0,
    "weight_decay": 1e-5,
    "epochs": 200,
    "patience": 30,
}


def sha256_indices(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def prepare_nested_indices() -> list[dict]:
    split = np.load(SPLIT_FILE)
    full_train = np.asarray(split["train_index"], dtype=np.int64)
    validation = np.asarray(split["val_index"], dtype=np.int64)
    if len(full_train) != 80_000 or len(validation) != 20_000:
        raise ValueError("Expected the frozen 80k/20k split.")
    if np.intersect1d(full_train, validation).size:
        raise ValueError("Frozen train/validation folds overlap.")
    permutation = np.random.default_rng(42).permutation(np.sort(full_train))
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    previous: set[int] = set()
    for size in TRAIN_SIZES:
        indices = np.sort(permutation[:size])
        current = set(indices.tolist())
        if not previous.issubset(current):
            raise RuntimeError(f"Nested-set invariant failed at {size}.")
        path = INDEX_DIR / f"nested_train_{size // 1000}k.npz"
        if path.exists():
            existing = np.load(path)
            if not np.array_equal(existing["train_index"], indices):
                raise ValueError(f"Existing nested indices differ from protocol: {path}")
        else:
            np.savez(
                path,
                train_index=indices,
                subset_random_state=np.array(42),
                full_train_fold_size=np.array(len(full_train)),
            )
        records.append(
            {
                "train_size": size,
                "path": str(path),
                "sha256_indices": sha256_indices(indices),
            }
        )
        previous = current
    return records


def build_tasks(index_records: list[dict]) -> list[dict]:
    path_by_size = {record["train_size"]: record["path"] for record in index_records}
    return [
        {
            "id": f"nested_train__{size // 1000}k__seed{seed}",
            "train_size": size,
            "seed": seed,
            "train_index_file": path_by_size[size],
        }
        for size in TRAIN_SIZES
        for seed in SEEDS
    ]


def write_status(path: Path, tasks: list[dict], completed: int, pending: int,
                 active: list[dict], failed: list[dict]) -> None:
    path.write_text(
        json.dumps(
            {
                "total": len(tasks),
                "completed": completed,
                "pending": pending,
                "active": len(active),
                "failed": failed,
                "updated_at": time.strftime("%F %T"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--slots-per-gpu", type=int, default=1)
    args = parser.parse_args()

    for path in (RUN_ROOT / "runs", RUN_ROOT / "checkpoints", RUN_ROOT / "predictions", RUN_ROOT / "logs"):
        path.mkdir(parents=True, exist_ok=True)
    index_records = prepare_nested_indices()
    tasks = build_tasks(index_records)
    (RUN_ROOT / "manifest.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    (RUN_ROOT / "protocol.json").write_text(
        json.dumps(
            {
                "role": "strictly nested MLP training-size ablation in 8k steps",
                "source": str(TRAIN_CSV),
                "fixed_split": str(SPLIT_FILE),
                "nested_subset_rule": "one random_state=42 permutation of the fixed 80k train fold; prefix subsets",
                "train_sizes": list(TRAIN_SIZES) + [80_000],
                "trained_here": list(TRAIN_SIZES),
                "reuse_80k": str(ROOT / "checkpoints/mlp"),
                "fixed_validation_size": 20_000,
                "evaluation_set": str(ROOT / "data/datasets/n_test_2k_leakage_free_seed42"),
                "final_test": str(ROOT / "data/datasets/n_test_2k_leakage_free_seed43_independent"),
                "features": FEATURES.split(","),
                "seeds": list(SEEDS),
                "configuration": CONFIG,
                "index_records": index_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    runs = RUN_ROOT / "runs"
    pending = deque(task for task in tasks if not (runs / f"{task['id']}.json").exists())
    completed = len(tasks) - len(pending)
    active: list[dict] = []
    failed: list[dict] = []
    slots = [int(gpu) for gpu in args.gpus.split(",") for _ in range(args.slots_per_gpu)]
    status_path = RUN_ROOT / "status.json"

    while pending or active:
        available = list(slots)
        for item in active:
            if item["proc"].poll() is None and item["gpu"] in available:
                available.remove(item["gpu"])
        while pending and available:
            task = pending.popleft()
            gpu = available.pop(0)
            output = runs / f"{task['id']}.json"
            log_handle = (RUN_ROOT / "logs" / f"{task['id']}.log").open("a", encoding="utf-8")
            command = [
                sys.executable,
                str(WORKER),
                "--train-csv", str(TRAIN_CSV),
                "--split-indices", str(SPLIT_FILE),
                "--train-index-file", task["train_index_file"],
                "--output", str(output),
                "--checkpoint-output", str(RUN_ROOT / "checkpoints" / f"{task['id']}.pt"),
                "--validation-predictions-output", str(RUN_ROOT / "predictions" / f"{task['id']}.npz"),
                "--experiment-id", task["id"],
                "--dimension", "nested_training_size",
                "--value-label", f"{task['train_size'] // 1000}k",
                "--features", FEATURES,
                "--seed", str(task["seed"]),
                "--hidden-dim", str(CONFIG["hidden_dim"]),
                "--depth", str(CONFIG["depth"]),
                "--dropout", str(CONFIG["dropout"]),
                "--lr", str(CONFIG["lr"]),
                "--batch-size", str(CONFIG["batch_size"]),
                "--weight-decay", str(CONFIG["weight_decay"]),
                "--epochs", str(CONFIG["epochs"]),
                "--patience", str(CONFIG["patience"]),
                "--device", "cuda:0",
            ]
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            process = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=environment,
                cwd=ROOT,
            )
            active.append({"task": task, "gpu": gpu, "proc": process, "log": log_handle})

        time.sleep(3)
        still_active = []
        for item in active:
            exit_code = item["proc"].poll()
            if exit_code is None:
                still_active.append(item)
                continue
            item["log"].close()
            output = runs / f"{item['task']['id']}.json"
            if exit_code == 0 and output.exists():
                completed += 1
            else:
                failed.append({"id": item["task"]["id"], "exit_code": exit_code})
        active = still_active
        write_status(status_path, tasks, completed, len(pending), active, failed)
        print(
            f"completed={completed}/{len(tasks)} active={len(active)} "
            f"pending={len(pending)} failed={len(failed)}",
            flush=True,
        )

    if failed:
        raise SystemExit(f"Nested training failures: {failed}")


if __name__ == "__main__":
    main()
