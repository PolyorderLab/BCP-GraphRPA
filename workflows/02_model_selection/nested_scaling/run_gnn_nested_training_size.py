#!/usr/bin/env python3
"""Train and evaluate the selected virtual-node GNN (C2) across nested training subsets from 8,000 to 80,000 samples."""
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
FINAL_ROOT = GNN_ROOT / "iterative_local_grid_c2_e5d1_80k_train_20k_val"
STUDY_ROOT = GNN_ROOT / "training_size_c2_nested_common_val_seed42"
DEFAULT_OUTPUT = STUDY_ROOT / "runs_nested_8k_to_80k_common_val_seed42"
WORKER = ROOT / "src/models/gnn_external_validation_worker.py"
TRAIN_DATA = ROOT / "data/datasets/n_train_100k"
VALIDATION_DATA = ROOT / "data/datasets/n_test_2k_leakage_free_seed42"
BASE_SPLIT = (
    FINAL_ROOT / "fixed_80k_20k_split_indices.npz"
    if (FINAL_ROOT / "fixed_80k_20k_split_indices.npz").is_file()
    else GNN_ROOT / "ablation_80k/runs_100k_fixed80_20_validation_only/fixed_80k_20k_split_indices.npz"
)
SHARED_CACHE = GNN_ROOT / "training_pool_size_80k/runs_10k_to_100k_validation_only/dataset_cache"
TRAIN_SIZES = tuple(range(8_000, 80_001, 8_000))
SEEDS = (202601, 202602, 202603, 202604, 202605)
HYPER = {
    "batch_size": 128,
    "learning_rate": 0.002,
    "hidden_dim": 512,
    "num_layers": 5,
    "dec_layers": 1,
}
CONDITION = "C2_virtualnode_learnable_node_full_edge"


def label(size: int) -> str:
    return f"{size // 1000}k"


def digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def listing_digest(path: Path) -> str:
    names = sorted(item.name for item in path.glob("*.yml"))
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def run_id(size: int, seed: int) -> str:
    return f"C2_nested_train__{label(size)}__seed{seed}"


def prepare_nested_indices(output: Path) -> dict[int, Path]:
    fixed = np.load(BASE_SPLIT)
    base_train = np.asarray(fixed["train_index"], dtype=np.int64)
    if len(base_train) != 80_000 or len(np.unique(base_train)) != 80_000:
        raise RuntimeError("Expected the frozen L0--L4 base split to contain 80k unique train indices")
    paths = {}
    previous: set[int] = set()
    records = []
    for size in TRAIN_SIZES:
        values = base_train[:size].copy()
        current = set(values.tolist())
        if not previous.issubset(current):
            raise RuntimeError(f"Nested-subset invariant failed at {label(size)}")
        path = output / "nested_indices" / f"nested_train_{label(size)}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            old = np.load(path)["train_index"]
            if not np.array_equal(old, values):
                raise RuntimeError(f"Existing nested indices changed: {path}")
        else:
            np.savez(path, train_index=values)
        paths[size] = path
        records.append(
            {
                "train_size": size,
                "path": str(path),
                "train_index_sha256": digest(values),
            }
        )
        previous = current
    return {"paths": paths, "records": records, "base_train_sha256": digest(base_train)}


def build_configs(output: Path, paths: dict[int, Path]) -> list[dict]:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "workflows/02_model_selection/supplementary_confirmation"))
    import train_single_chin_supplementary_confirmation as source

    configs = []
    for size in TRAIN_SIZES:
        for seed in SEEDS:
            cfg = source.condition_config(CONDITION)
            cfg.update(HYPER)
            cfg.update(
                {
                    "run_id": run_id(size, seed),
                    "seed": seed,
                    "train_size": size,
                    "train_size_label": label(size),
                    "train_data_dir": str(TRAIN_DATA),
                    "train_indices_path": str(paths[size]),
                    "validation_data_dir": str(VALIDATION_DATA),
                    "test_data_dir": "SEALED: not available to this development-validation worker",
                    "validation_size": 2_000,
                    "dataset_cache_dir": str(SHARED_CACHE),
                    "epochs": 200,
                    "early_stopping_patience": 30,
                    "optimizer": "Adam",
                    "loss": "MSE on log10(chiN*)",
                    "frozen_hyperparameters": True,
                    "protocol_version": "c2_nested_common_seed42_validation_20260825",
                }
            )
            configs.append(cfg)
    return configs


def write_protocol(output: Path, nested: dict, configs: list[dict]) -> None:
    payload = {
        "purpose": "clean nested training-size curve for Figure 6(f)",
        "condition": CONDITION,
        "frozen_hyperparameters": HYPER,
        "train_data_source": str(TRAIN_DATA),
        "base_training_indices_source": str(BASE_SPLIT),
        "nested_rule": "take deterministic prefixes of the frozen L0--L4 80k training-index order",
        "nested_subsets": nested["records"],
        "common_development_validation": str(VALIDATION_DATA),
        "common_development_validation_yml_listing_sha256": listing_digest(VALIDATION_DATA),
        "common_development_validation_size": 2_000,
        "seeds": SEEDS,
        "training_runs_required": len(configs),
        "scientific_status": "development validation; not sealed final-test performance",
    }
    if "base_train_sha256" in nested:
        payload["base_training_indices_sha256"] = nested["base_train_sha256"]
    (output / "protocol.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")


def summarize(output: Path, configs: list[dict]) -> None:
    rows = []
    for size in TRAIN_SIZES:
        items = [cfg for cfg in configs if cfg["train_size"] == size]
        values = []
        for cfg in items:
            metrics = json.loads(
                (output / "runs" / cfg["run_id"] / "metrics.json").read_text(encoding="utf-8")
            )
            values.append(float(metrics["development_validation_mape_percent"]))
        rows.append(
            {
                "train_size": size,
                "train_size_label": label(size),
                "common_validation_size": 2_000,
                "n_seeds": len(values),
                "development_validation_mape_mean_percent": mean(values),
                "development_validation_mape_sd_percent": stdev(values),
                "development_validation_mape_median_percent": median(values),
                "runs_above_5_percent": sum(value > 5.0 for value in values),
                "development_validation_mape_per_seed_percent": json.dumps(values),
            }
        )
    summary = output / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    with (summary / "nested_training_size_common_validation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--slots-per-gpu", type=int, default=2)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    for name in ("configs", "runs", "logs", "summary", "figures"):
        (output / name).mkdir(parents=True, exist_ok=True)
    nested = prepare_nested_indices(output)
    configs = build_configs(output, nested["paths"])
    for cfg in configs:
        path = output / "configs" / f"{cfg['run_id']}.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != cfg:
            raise RuntimeError(f"Existing config changed: {path}")
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    write_protocol(output, nested, configs)
    if args.prepare_only:
        print(f"prepared={len(configs)}", flush=True)
        return

    pending = deque(
        cfg
        for cfg in configs
        if not (output / "runs" / cfg["run_id"] / "metrics.json").is_file()
    )
    active = []
    retries: dict[str, int] = {}
    slots = [gpu.strip() for gpu in args.gpus.split(",") for _ in range(args.slots_per_gpu)]
    total = len(configs)
    while pending or active:
        used = {gpu: sum(item["gpu"] == gpu for item in active) for gpu in set(slots)}
        free = []
        for gpu in slots:
            if used.get(gpu, 0):
                used[gpu] -= 1
            else:
                free.append(gpu)
        while pending and free:
            cfg, gpu = pending.popleft(), free.pop(0)
            run_dir = output / "runs" / cfg["run_id"]
            run_dir.mkdir(exist_ok=True)
            log_path = output / "logs" / f"{cfg['run_id']}.log"
            log_handle = log_path.open("a", encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            command = [
                sys.executable,
                str(WORKER),
                "--config-json",
                str(output / "configs" / f"{cfg['run_id']}.json"),
                "--train-indices",
                cfg["train_indices_path"],
                "--output-dir",
                str(run_dir),
                "--device",
                "cuda:0",
            ]
            proc = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log_handle, stderr=subprocess.STDOUT
            )
            active.append(
                {"cfg": cfg, "gpu": gpu, "proc": proc, "log": log_handle, "log_path": log_path}
            )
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
            metrics = output / "runs" / cfg["run_id"] / "metrics.json"
            if code == 0 and metrics.is_file():
                score = json.loads(metrics.read_text(encoding="utf-8"))[
                    "development_validation_mape_percent"
                ]
                print(f"finished {cfg['run_id']} val_MAPE={score:.6f}%", flush=True)
            elif retries.get(cfg["run_id"], 0) < args.max_retries:
                retries[cfg["run_id"]] = retries.get(cfg["run_id"], 0) + 1
                pending.append(cfg)
                print(f"retry={retries[cfg['run_id']]} {cfg['run_id']}", flush=True)
            else:
                raise RuntimeError(f"Failed: {cfg['run_id']}; see {item['log_path']}")
        active = remaining
        completed = total - len(pending) - len(active)
        print(f"completed={completed}/{total} active={len(active)}", flush=True)
    summarize(output, configs)
    print(f"training_complete={total}", flush=True)


if __name__ == "__main__":
    main()
