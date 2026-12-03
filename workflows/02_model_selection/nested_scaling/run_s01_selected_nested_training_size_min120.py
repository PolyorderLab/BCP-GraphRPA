#!/usr/bin/env python3
"""Train and evaluate the baseline virtual-node GNN (S01) across nested training subsets from 8,000 to 80,000 samples."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
GNN_ROOT = ROOT / "results/source_data/model_selection/gnn"
STUDY_ROOT = GNN_ROOT / "training_size_s01_selected_nested_common_val_seed42_min120"
OUTPUT = STUDY_ROOT / "runs_nested_8k_to_80k_common_val_seed42_min120"
WORKER = ROOT / "src/models/gnn_external_validation_worker.py"
TRAIN_DATA = ROOT / "data/datasets/n_train_100k"
VALIDATION_DATA = ROOT / "data/datasets/n_test_2k_leakage_free_seed42"
BASE_SPLIT = GNN_ROOT / "hyperparameter_selection_80k/runs_100k_fixed80_20_validation_only/fixed_80k_20k_split_indices.npz"
CACHE = GNN_ROOT / "training_pool_size_80k/runs_10k_to_100k_validation_only/dataset_cache"
SIZES = tuple(range(8_000, 80_001, 8_000))
SEEDS = (202601, 202602, 202603, 202604, 202605)
HYPER = {
    "batch_size": 64,
    "learning_rate": 0.004,
    "hidden_dim": 512,
    "num_layers": 5,
    "dec_layers": 1,
}
CONDITION = "S01_full_virtualnode_free_branch_degree_full_edge"
PROTOCOL_VERSION = "s01_selected_nested_common_seed42_min120_20260827"


def digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def label(size: int) -> str:
    return f"{size // 1000}k"


def run_id(size: int, seed: int) -> str:
    return f"S01_selected_nested_min120__{label(size)}__seed{seed}"


def prepare_indices(output: Path) -> tuple[dict[int, Path], str]:
    base = np.asarray(np.load(BASE_SPLIT)["train_index"], dtype=np.int64)
    if len(base) != 80_000 or len(np.unique(base)) != 80_000:
        raise RuntimeError("Expected 80k unique frozen OFAT training indices")
    paths: dict[int, Path] = {}
    previous: set[int] = set()
    for size in SIZES:
        indices = base[:size].copy()
        current = set(indices.tolist())
        if not previous.issubset(current):
            raise RuntimeError(f"Nested-index invariant failed at {label(size)}")
        path = output / "nested_indices" / f"nested_train_{label(size)}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not np.array_equal(np.load(path)["train_index"], indices):
            raise RuntimeError(f"Immutable indices changed: {path}")
        if not path.exists():
            np.savez(path, train_index=indices)
        paths[size] = path
        previous = current
    return paths, digest(base)


def build_configs(index_paths: dict[int, Path]) -> list[dict]:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "workflows/02_model_selection/supplementary_confirmation"))
    import train_single_chin_supplementary_confirmation as source

    records = []
    for size in SIZES:
        for seed in SEEDS:
            cfg = source.condition_config(CONDITION)
            cfg.update(HYPER)
            cfg.update({
                "run_id": run_id(size, seed),
                "seed": seed,
                "train_size": size,
                "train_size_label": label(size),
                "train_data_dir": str(TRAIN_DATA),
                "train_indices_path": str(index_paths[size]),
                "validation_data_dir": str(VALIDATION_DATA),
                "validation_size": 2_000,
                "dataset_cache_dir": str(CACHE),
                "epochs": 200,
                "minimum_epochs": 120,
                "early_stopping_patience": 30,
                "test_data_dir": "SEALED: not available to this development-validation worker",
                "optimizer": "Adam",
                "loss": "MSE on log10(chiN*)",
                "frozen_hyperparameters": True,
                "protocol_version": PROTOCOL_VERSION,
                "selected_hyperparameters": HYPER,
                "development_validation_accessed_during_training": True,
                "final_test_accessed": False,
                "model_identity": "S01|virtual_node|full_[f,A/B]|b64|lr0.004|h512|E5|D1",
            })
            records.append(cfg)
    return records


def write_metadata(output: Path, base_digest: str, records: list[dict]) -> None:
    for cfg in records:
        path = output / "configs" / f"{cfg['run_id']}.json"
        payload = json.dumps(cfg, indent=2)
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            raise RuntimeError(f"Immutable config changed: {path}")
        path.write_text(payload, encoding="utf-8")
    protocol = {
        "purpose": "training-size curve for the selected S01 input and selected hyperparameters",
        "condition": CONDITION,
        "graph": "original bidirectional + virtual node",
        "node_features": "[is_free_end, is_branch_point, degree]",
        "edge_features": "[f, A/B]",
        "frozen_hyperparameters": HYPER,
        "base_training_indices_source": str(BASE_SPLIT),
        "base_training_indices_sha256": base_digest,
        "nested_rule": "deterministic prefixes of the frozen OFAT 80k training-index order",
        "train_sizes": list(SIZES),
        "common_development_validation": str(VALIDATION_DATA),
        "common_development_validation_size": 2_000,
        "seeds": list(SEEDS),
        "epochs_maximum": 200,
        "minimum_epochs": 120,
        "early_stopping_patience": 30,
        "protocol_version": PROTOCOL_VERSION,
        "final_test_accessed": False,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def summarize(output: Path, records: list[dict]) -> None:
    rows = []
    for size in SIZES:
        values = []
        for cfg in (item for item in records if item["train_size"] == size):
            path = output / "runs" / cfg["run_id"] / "metrics.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            if metrics.get("minimum_epochs") != 120 or metrics.get("final_test_accessed") is not False:
                raise RuntimeError(f"Protocol mismatch: {cfg['run_id']}")
            values.append(float(metrics["development_validation_mape_percent"]))
        rows.append({
            "train_size": size,
            "train_size_label": label(size),
            "common_validation_size": 2_000,
            "n_seeds": len(values),
            "development_validation_mape_mean_percent": mean(values),
            "development_validation_mape_sd_percent": stdev(values),
            "development_validation_mape_median_percent": median(values),
            "development_validation_mape_per_seed_percent": json.dumps(values),
        })
    path = output / "summary/s01_selected_nested_min120_common_validation_summary.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(records: list[dict], output: Path, gpus: str, slots_per_gpu: int, retries: int) -> None:
    pending = deque(cfg for cfg in records if not (output / "runs" / cfg["run_id"] / "metrics.json").is_file())
    slots = [gpu.strip() for gpu in gpus.split(",") for _ in range(slots_per_gpu)]
    active: list[dict] = []
    attempts: dict[str, int] = {}
    while pending or active:
        occupied = [item["gpu"] for item in active]
        free = list(slots)
        for gpu in occupied:
            free.remove(gpu)
        while pending and free:
            cfg, gpu = pending.popleft(), free.pop(0)
            run_dir = output / "runs" / cfg["run_id"]
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = output / "logs" / f"{cfg['run_id']}.log"
            log = log_path.open("a", encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            command = [
                sys.executable, str(WORKER),
                "--config-json", str(output / "configs" / f"{cfg['run_id']}.json"),
                "--train-indices", cfg["train_indices_path"],
                "--output-dir", str(run_dir),
                "--device", "cuda:0",
            ]
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            active.append({"cfg": cfg, "gpu": gpu, "proc": process, "log": log, "log_path": log_path})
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
            metric = output / "runs" / cfg["run_id"] / "metrics.json"
            if code == 0 and metric.is_file():
                print(f"finished {cfg['run_id']}", flush=True)
            elif attempts.get(cfg["run_id"], 0) < retries:
                attempts[cfg["run_id"]] = attempts.get(cfg["run_id"], 0) + 1
                pending.append(cfg)
                print(f"retrying {cfg['run_id']}", flush=True)
            else:
                raise RuntimeError(f"Failed: {cfg['run_id']}; see {item['log_path']}")
        active = remaining
        print(f"completed={len(records)-len(pending)-len(active)}/{len(records)} active={len(active)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--slots-per-gpu", type=int, default=2)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    for name in ("configs", "runs", "logs", "summary", "figures"):
        (output / name).mkdir(parents=True, exist_ok=True)
    paths, base_digest = prepare_indices(output)
    records = build_configs(paths)
    write_metadata(output, base_digest, records)
    if args.prepare_only:
        print(f"prepared={len(records)}", flush=True)
        return
    run(records, output, args.gpus, args.slots_per_gpu, args.max_retries)
    summarize(output, records)
    print(f"training_complete={len(records)}", flush=True)


if __name__ == "__main__":
    main()
