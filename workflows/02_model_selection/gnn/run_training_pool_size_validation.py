#!/usr/bin/env python3
"""Evaluate the frozen virtual-node GNN across development-pool sizes from 10,000 to 100,000 samples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[3]
GNN_ROOT = ROOT / "results/source_data/model_selection/gnn"
HYPER_ROOT = GNN_ROOT / "hyperparameter_selection_80k/runs_100k_fixed80_20_validation_only"
ABLATION_ROOT = GNN_ROOT / "ablation_80k/runs_100k_fixed80_20_validation_only"
DEFAULT_OUTPUT = GNN_ROOT / "training_pool_size_80k/runs_10k_to_100k_validation_only"
SEEDS = (202601, 202602, 202603, 202604, 202605)
POOL_SIZES = tuple(range(10_000, 100_001, 10_000))


def digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def frozen_hyperparameters() -> dict:
    payload = json.loads(
        (HYPER_ROOT / "summary/selected_by_validation_mape.json").read_text(encoding="utf-8")
    )
    raw = payload["selected_values"]
    return {
        "batch_size": int(raw["batch_size"]),
        "learning_rate": float(raw["learning_rate"]),
        "hidden_dim": int(raw["hidden_dim"]),
        "num_layers": int(raw["num_layers"]),
        "dec_layers": int(raw["dec_layers"]),
    }


def size_label(size: int) -> str:
    return f"{size // 1000}k"


def prepare_split(output_dir: Path, size: int) -> dict:
    train, val = train_test_split(np.arange(size), test_size=0.2, random_state=42)
    split_path = output_dir / "splits" / f"fixed_80_20_pool_{size_label(size)}.npz"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    if split_path.exists():
        old = np.load(split_path)
        if not (np.array_equal(old["train_index"], train) and np.array_equal(old["val_index"], val)):
            raise RuntimeError(f"Existing split differs for pool size {size}.")
    else:
        np.savez(split_path, train_index=train, val_index=val)
    return {
        "pool_size": size,
        "train_size": int(len(train)),
        "validation_size": int(len(val)),
        "random_state": 42,
        "train_index_sha256": digest(train),
        "validation_index_sha256": digest(val),
        "path": str(split_path),
    }


def build_tasks(output_dir: Path, frozen: dict, splits: dict[int, dict]) -> list[dict]:
    tasks = []
    for size in POOL_SIZES:
        label = size_label(size)
        data_dir = ROOT / f"data/datasets/n_train_{label}"
        if not data_dir.is_dir():
            raise FileNotFoundError(data_dir)
        for seed in SEEDS:
            config = {
                **frozen,
                "run_id": f"pool_size__{label}__seed{seed}",
                "seed": seed,
                "pool_size": size,
                "pool_size_label": label,
                "train_size": splits[size]["train_size"],
                "validation_size": splits[size]["validation_size"],
                "train_data_dir": str(data_dir),
                "dataset_cache_dir": str(output_dir / "dataset_cache"),
                "test_data_dir": "SEALED: not available to validation worker",
                "epochs": 200,
                "early_stopping_patience": 30,
                "val_fraction": 0.2,
                "split_random_state": 42,
                "optimizer": "Adam",
                "loss": "MSE on log10(chiN*)",
                "graph_builder": "virtual_node",
                "node_builder": "free_branch_degree",
                "edge_mode": "full",
                "condition_key": "S01_full_virtualnode_free_branch_degree_full_edge",
                "aliases": ["A1", "B1", "C1"],
                "group_labels": ["training + validation pool-size ablation"],
                "condition_label": "full virtual-node baseline",
                "graph_label": "original bidirectional + virtual node",
                "node_features_label": "[is_free_end, is_branch_point, degree]",
                "edge_features_label": "[f, A/B]",
                "frozen_hyperparameters": True,
            }
            tasks.append(config)
    return tasks


def summarize(run_root: Path, summary_dir: Path) -> None:
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(run_root.glob("*/metrics.json"))]
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["pool_size"]), []).append(row)
    summary = []
    for size in POOL_SIZES:
        items = grouped.get(size, [])
        if len(items) != len(SEEDS):
            continue
        scores = [float(item["validation_mape_percent"]) for item in items]
        summary.append({
            "pool_size": size,
            "pool_size_label": size_label(size),
            "train_size": int(items[0]["train_size"]),
            "validation_size": int(items[0]["validation_size"]),
            "n_seeds": len(items),
            "validation_mape_mean_percent": mean(scores),
            "validation_mape_sd_percent": stdev(scores),
            "validation_mape_per_seed_percent": json.dumps(scores),
        })
    summary_dir.mkdir(parents=True, exist_ok=True)
    columns = list(summary[0]) if summary else ["pool_size"]
    with (summary_dir / "training_pool_size_validation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary)
    (summary_dir / "training_pool_size_validation_summary.json").write_text(
        json.dumps({"final_test_status": "sealed", "pool_sizes": summary}, indent=2),
        encoding="utf-8",
    )


def wait_for_ablation() -> None:
    expected = 45
    while True:
        completed = len(list((ABLATION_ROOT / "runs").glob("*/metrics.json")))
        if completed >= expected:
            print(f"ablation_complete={completed}/{expected}", flush=True)
            return
        masters = 0
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ")
                masters += b"run_ablation_validation.py" in cmdline
            except (FileNotFoundError, PermissionError):
                pass
        print(f"waiting_for_ablation={completed}/{expected} master={masters}", flush=True)
        if masters == 0:
            raise RuntimeError("GNN ablation stopped before completing 45 runs.")
        time.sleep(60)


def gpu_index_by_pid() -> dict[int, int]:
    """Map visible CUDA process IDs to physical GPU indices."""
    try:
        gpu_rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()
        uuid_to_index = {row.split(", ")[1]: int(row.split(", ")[0]) for row in gpu_rows}
        app_rows = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
        return {int(row.split(", ")[1]): uuid_to_index[row.split(", ")[0]] for row in app_rows}
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError, IndexError):
        return {}


def adopt_active_workers(pending: deque, runs: Path, logs: Path) -> list[dict]:
    """Adopt active pool-size validation workers started by a previous scheduler."""
    try:
        ps_rows = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True).splitlines()
    except (OSError, subprocess.CalledProcessError):
        return []
    pending_by_output = {
        str((runs / task["run_id"]).resolve()): task for task in pending
    }
    pid_to_gpu = gpu_index_by_pid()
    pool_rows = [
        row for row in ps_rows
        if "gnn_validation_worker.py" in row and "training_pool_size_80k" in row
    ]
    if pool_rows and not pid_to_gpu:
        raise RuntimeError("Cannot map active pool-size workers to GPUs; refusing unsafe restart.")
    adopted = []
    for row in pool_rows:
        pid_text, args = row.strip().split(None, 1)
        match = re.search(r"--output-dir\s+(\S+)", args)
        if not match:
            continue
        task = pending_by_output.pop(str(Path(match.group(1)).resolve()), None)
        if task is None:
            continue
        pid = int(pid_text)
        adopted.append({
            "task": task,
            "gpu": str(pid_to_gpu.get(pid, 0)),
            "process": None,
            "pid": pid,
            "log": None,
            "log_path": logs / f"{task['run_id']}.log",
        })
    pending.clear()
    pending.extend(pending_by_output.values())
    return adopted


def adopted_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--slots-per-gpu", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--wait-for-ablation", action="store_true")
    args = parser.parse_args()

    frozen = frozen_hyperparameters()
    splits = {size: prepare_split(args.output_dir, size) for size in POOL_SIZES}
    configs, runs, logs = (args.output_dir / name for name in ("configs", "runs", "logs"))
    for directory in (configs, runs, logs):
        directory.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(args.output_dir, frozen, splits)
    (args.output_dir / "manifest.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    (args.output_dir / "protocol.json").write_text(json.dumps({
        "phase": "validation-only training + validation pool-size ablation",
        "pool_sizes": POOL_SIZES,
        "split_rule": "80% train / 20% validation, random_state=42 within each pool",
        "splits": list(splits.values()),
        "seeds": SEEDS,
        "frozen_hyperparameters": frozen,
        "frozen_from": str(HYPER_ROOT / "summary/selected_by_validation_mape.json"),
        "final_test": str(ROOT / "data/datasets/n_test_2k_leakage_free_seed42"),
        "final_test_policy": "not read in this phase",
    }, indent=2), encoding="utf-8")
    for task in tasks:
        (configs / f"{task['run_id']}.json").write_text(json.dumps(task, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(f"Prepared {len(tasks)} runs across {len(POOL_SIZES)} pool sizes.")
        return
    if args.wait_for_ablation:
        wait_for_ablation()

    pending = deque(task for task in tasks if not (runs / task["run_id"] / "metrics.json").exists())
    active: list[dict] = adopt_active_workers(pending, runs, logs)
    if active:
        print(f"adopted={len(active)} active pool-size worker(s)", flush=True)
    retries: dict[str, int] = {}
    slots = [gpu for gpu in args.gpus.split(",") for _ in range(args.slots_per_gpu)]
    worker = ROOT / "src/models/gnn_validation_worker.py"
    while pending or active:
        used = {gpu: sum(item["gpu"] == gpu for item in active) for gpu in set(slots)}
        free = []
        for gpu in slots:
            if used.get(gpu, 0):
                used[gpu] -= 1
            else:
                free.append(gpu)
        while pending and free:
            task, gpu = pending.popleft(), free.pop(0)
            run_dir = runs / task["run_id"]
            run_dir.mkdir(exist_ok=True)
            log_path = logs / f"{task['run_id']}.log"
            log_handle = log_path.open("a", encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            split_path = args.output_dir / "splits" / f"fixed_80_20_pool_{task['pool_size_label']}.npz"
            command = [
                sys.executable, str(worker),
                "--config-json", str(configs / f"{task['run_id']}.json"),
                "--split-indices", str(split_path),
                "--output-dir", str(run_dir),
                "--device", "cuda:0",
            ]
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
            active.append({"task": task, "gpu": gpu, "process": process, "pid": process.pid, "log": log_handle, "log_path": log_path})
        time.sleep(3)
        remaining = []
        for item in active:
            if item["process"] is None:
                code = None if adopted_running(item["pid"]) else (
                    0 if (runs / item["task"]["run_id"] / "metrics.json").exists() else 1
                )
            else:
                code = item["process"].poll()
            if code is None:
                remaining.append(item)
                continue
            if item["log"] is not None:
                item["log"].close()
            run_id = item["task"]["run_id"]
            if code and retries.get(run_id, 0) < args.max_retries:
                retries[run_id] = retries.get(run_id, 0) + 1
                pending.append(item["task"])
            elif code:
                raise SystemExit(f"Failed: {run_id}; see {item['log_path']}")
        active = remaining
        completed = len(tasks) - len(pending) - len(active)
        print(f"completed={completed}/{len(tasks)} active={len(active)}", flush=True)
    summarize(runs, args.output_dir / "summary")


if __name__ == "__main__":
    main()
