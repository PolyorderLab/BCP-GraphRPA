#!/usr/bin/env python3
"""Train and evaluate the selected virtual-node GNN (C2) across block-stratified nested training subsets."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gnn_parallel_scheduler

from stratified_nested_common import (
    block_labels,
    build_stratified_nested_indices,
    load_sample_ids,
    write_indices,
)

GNN_ROOT = ROOT / "results/source_data/model_selection/gnn"
SOURCE = HERE / "run_gnn_nested_training_size.py"
DESCRIPTORS = ROOT / "results/source_data/model_selection/mlp/hyperparameter_selection_80k/data/n_train_100k_descriptor_matrix.csv"
OUTPUT = ROOT / "results/source_data/model_selection/nested_scaling/gnn"
SIZES = tuple(range(8_000, 80_001, 8_000))


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    source = load_module(SOURCE, "c2_nested_source")
    for name in ("configs", "runs", "logs", "summary", "figures", "nested_indices"):
        (output / name).mkdir(parents=True, exist_ok=True)

    fixed = np.load(source.BASE_SPLIT)
    pool = np.asarray(fixed["train_index"], dtype=np.int64)
    labels = block_labels(load_sample_ids(DESCRIPTORS))
    subsets, audit = build_stratified_nested_indices(pool, labels, SIZES)
    write_indices(output / "nested_indices", subsets, audit, train_key="train_index")
    paths = {size: output / "nested_indices" / f"nested_train_{size // 1000}k.npz" for size in SIZES}
    records = source.build_configs(output, paths)
    records.sort(key=lambda item: (-int(item["train_size"]), int(item["seed"])))
    for cfg in records:
        cfg["sampling_rule"] = "block-count-stratified strict nested prefixes"
        cfg["sampling_random_state"] = 42
        cfg["protocol_version"] = "c2_block_stratified_nested_common_seed42_20260921"
        (output / "configs" / f"{cfg['run_id']}.json").write_text(
            json.dumps(cfg, indent=2), encoding="utf-8"
        )
    nested = {
        "paths": paths,
        "records": [
            {
                "train_size": size,
                "path": str(paths[size]),
            }
            for size in SIZES
        ],
    }
    source.write_protocol(output, nested, records)
    protocol_path = output / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol.update({
        "runner": str(Path(__file__).resolve()),
        "source_runner": str(SOURCE),
        "nested_rule": "within each 2/3/4/5-block stratum: one random_state=42 permutation; every requested size uses monotone largest-remainder quotas proportional to the frozen 80k pool",
        "stratification_audit": str(output / "nested_indices/stratification_audit.json"),
        "protocol_version": "c2_block_stratified_nested_common_seed42_20260921",
    })
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(json.dumps({"prepared": len(records), "output": str(output)}, indent=2))
        return
    gnn_parallel_scheduler.run(
        records,
        output,
        args.gpus,
        args.slots_per_gpu,
        retries=2,
        worker=source.WORKER,
        cwd=source.ROOT,
    )
    source.summarize(output, records)
    completed = sum(1 for _ in (output / "runs").glob("C2_nested_train__*/metrics.json"))
    if completed != len(records):
        raise RuntimeError(f"Expected {len(records)} C2 runs, found {completed}")
    (output / "COMPLETED.json").write_text(
        json.dumps({"status": "complete", "training_runs": completed}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"training_complete": completed, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
