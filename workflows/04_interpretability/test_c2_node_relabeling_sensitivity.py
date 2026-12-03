#!/usr/bin/env python3
"""Measure C2 final-checkpoint sensitivity to graph-node relabeling.

For each graph, a relabeling is a permutation ``new_node -> old_node``.  Node
rows are reordered accordingly and every edge endpoint is mapped with the
inverse permutation, so topology, node attributes, edge attributes, and target
are all unchanged.  The virtual node is added only afterwards by the exact
production wrapper.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "workflows/02_model_selection/supplementary_confirmation"))

import train_single_chin_supplementary_confirmation as source
from src.data_utils import load_and_process_dataset
from src.models.gnn_validation_worker import evaluate


MODEL_ROOT = ROOT / "checkpoints/gnn"
TEST_DIR = ROOT / "data/datasets/n_test_2k_leakage_free_seed43_independent"
CACHE = ROOT / "data/interpretability/seed43/seed43_parsed_graphs.pt"
OUTPUT = ROOT / "results/source_data/interpretability/node_relabeling_sensitivity_seed43_independent"
SEEDS = tuple(range(202601, 202606))


def checkpoint_records() -> list[tuple[dict, Path]]:
    records = []
    for seed in SEEDS:
        directory = MODEL_ROOT / f"seed{seed}"
        config_path, checkpoint = directory / "metrics.json", directory / "best_model.pth"
        if not config_path.is_file() or not checkpoint.is_file():
            raise FileNotFoundError(f"Incomplete final checkpoint: {directory}")
        records.append((json.loads(config_path.read_text(encoding="utf-8")), checkpoint))
    return records


def source_data() -> list:
    if CACHE.is_file():
        return torch.load(CACHE, map_location="cpu", weights_only=False)
    data = load_and_process_dataset(str(TEST_DIR), task_type="chiN")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, CACHE)
    return data


def relabel_graph(data, rng: np.random.Generator):
    """Return an isomorphic graph with randomly reassigned actual node IDs."""
    out = data.clone()
    num_nodes = int(data.x.size(0))
    new_to_old = torch.as_tensor(rng.permutation(num_nodes), dtype=torch.long)
    old_to_new = torch.empty(num_nodes, dtype=torch.long)
    old_to_new[new_to_old] = torch.arange(num_nodes, dtype=torch.long)
    out.x = data.x[new_to_old].clone()
    out.edge_index = old_to_new[data.edge_index].clone()
    return out


def permutation_round(data: list, rng_seed: int) -> list:
    rng = np.random.default_rng(rng_seed)
    return [relabel_graph(graph, rng) for graph in data]


def predict(model, dataset, device: torch.device, batch_size: int) -> np.ndarray:
    predictions, _, _ = evaluate(model, DataLoader(dataset, batch_size=batch_size, shuffle=False), device)
    return predictions


def summarize_delta(base_log: np.ndarray, relabeled_log: np.ndarray) -> dict[str, float]:
    delta_log = relabeled_log - base_log
    # This is |relabeled prediction - original prediction| / original prediction.
    relative_percent = np.abs(np.power(10.0, delta_log) - 1.0) * 100.0
    return {
        "mean_abs_delta_log10": float(np.mean(np.abs(delta_log))),
        "median_abs_delta_log10": float(np.median(np.abs(delta_log))),
        "p95_abs_delta_log10": float(np.quantile(np.abs(delta_log), 0.95)),
        "max_abs_delta_log10": float(np.max(np.abs(delta_log))),
        "mean_abs_relative_change_percent": float(np.mean(relative_percent)),
        "median_abs_relative_change_percent": float(np.median(relative_percent)),
        "p95_abs_relative_change_percent": float(np.quantile(relative_percent, 0.95)),
        "max_abs_relative_change_percent": float(np.max(relative_percent)),
        "fraction_relative_change_gt_1pct": float(np.mean(relative_percent > 1.0)),
        "fraction_relative_change_gt_5pct": float(np.mean(relative_percent > 5.0)),
        "pearson_original_vs_relabelled": float(np.corrcoef(base_log, relabeled_log)[0, 1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--permutations", type=int, default=10)
    parser.add_argument("--rng-seed", type=int, default=20260904)
    args = parser.parse_args()
    if args.permutations < 1:
        raise ValueError("--permutations must be positive")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    raw_data = source_data()
    configs = checkpoint_records()
    base_data = source.build_wrapped_dataset(raw_data, configs[0][0])
    relabeled_rounds = [
        source.build_wrapped_dataset(permutation_round(raw_data, args.rng_seed + round_id), configs[0][0])
        for round_id in range(args.permutations)
    ]
    round_seeds = [args.rng_seed + i for i in range(args.permutations)]
    metadata = {
        "protocol": "Independent seed43 2k graphs; each round independently applies one random actual-node relabeling per graph.",
        "relabeling": "new_node_to_old permutation; node rows reordered and edge endpoints mapped with its inverse; edge attributes and topology unchanged.",
        "model": "C2 virtual-node model with learnable node embeddings; virtual node is appended after relabeling by the production wrapper.",
        "test_dir": str(TEST_DIR), "n_graphs": len(raw_data), "n_permutations": args.permutations,
        "round_rng_seeds": round_seeds, "device": str(device), "batch_size": args.batch_size,
        "checkpoint_sha256": {str(cfg["seed"]): hashlib.sha256(path.read_bytes()).hexdigest() for cfg, path in configs},
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    rows, artifacts = [], {}
    for config, checkpoint in configs:
        seed = int(config["seed"])
        model = source.build_model(config, base_data, device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        base_log = predict(model, base_data, device, args.batch_size)
        permuted_log = np.stack([predict(model, dataset, device, args.batch_size) for dataset in relabeled_rounds])
        row = {"seed": seed, **summarize_delta(np.tile(base_log, args.permutations), permuted_log.reshape(-1))}
        rows.append(row)
        artifacts[f"seed{seed}_base_prediction_log10"] = base_log
        artifacts[f"seed{seed}_relabelled_prediction_log10"] = permuted_log
        print(
            f"seed={seed}: mean |delta|={row['mean_abs_relative_change_percent']:.3f}%, "
            f"p95={row['p95_abs_relative_change_percent']:.3f}%, max={row['max_abs_relative_change_percent']:.3f}%",
            flush=True,
        )

    columns = list(rows[0])
    with (OUTPUT / "per_checkpoint_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    aggregate = {key: float(np.mean([row[key] for row in rows])) for key in columns if key != "seed"}
    summary = {"per_checkpoint": rows, "mean_over_five_checkpoints": aggregate}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUTPUT / "predictions.npz", **artifacts)
    print(json.dumps(summary["mean_over_five_checkpoints"], indent=2), flush=True)


if __name__ == "__main__":
    main()
