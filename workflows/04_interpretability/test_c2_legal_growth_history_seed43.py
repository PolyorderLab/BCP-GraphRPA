#!/usr/bin/env python3
"""Evaluate frozen GNN prediction stability across valid tree-growth node orderings."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "workflows/02_model_selection/supplementary_confirmation"))

import train_single_chin_supplementary_confirmation as source  # noqa: E402
from src.data_utils import load_and_process_dataset  # noqa: E402
from src.models.gnn_validation_worker import evaluate  # noqa: E402

DEFAULT_CHECKPOINT_ROOT = ROOT / "checkpoints/gnn"
DEFAULT_TEST_DIR = ROOT / "data/datasets/n_test_2k_leakage_free_seed43_independent"
DEFAULT_CACHE = ROOT / "data/interpretability/seed43/seed43_parsed_graphs.pt"
DEFAULT_OUTPUT = ROOT / "results/source_data/interpretability/legal_growth_history_sensitivity_seed43"
SEEDS = tuple(range(202601, 202606))


def valid_orders(data) -> list[tuple[int, ...]]:
    """Enumerate valid sequential tree-growth orders for the physical graph."""
    physical = sorted(set(data.edge_index.reshape(-1).tolist()))
    if physical != list(range(len(physical))):
        raise ValueError("Expected generator layout: physical nodes in a contiguous prefix")
    adjacency = {u: set() for u in physical}
    for u, v in data.edge_index.t().tolist():
        adjacency[u].add(v)
        adjacency[v].add(u)
    orders: list[tuple[int, ...]] = []

    def extend(order: list[int], seen: set[int]) -> None:
        if len(order) == len(physical):
            orders.append(tuple(order))
            return
        for node in sorted({v for u in seen for v in adjacency[u]} - seen):
            extend(order + [node], seen | {node})

    for root in physical:
        extend([root], {root})
    return orders


def relabel_to_history(data, order: tuple[int, ...]):
    out = data.clone()
    n = len(order)
    slots = data.x.size(0)
    old_to_new = torch.arange(slots, dtype=torch.long)
    old_to_new[torch.tensor(order)] = torch.arange(n, dtype=torch.long)
    out.x = data.x.clone()
    out.x[:n] = data.x[torch.tensor(order)]
    out.edge_index = old_to_new[data.edge_index].clone()
    return out


def predict(model, dataset, device: torch.device, batch_size: int) -> np.ndarray:
    return evaluate(model, DataLoader(dataset, batch_size=batch_size, shuffle=False), device)[0]


def metrics(base: np.ndarray, alternative: np.ndarray) -> dict[str, float]:
    delta = alternative - base
    relative = np.abs(10.0 ** delta - 1.0) * 100.0
    return {
        "mean_abs_relative_change_percent": float(relative.mean()),
        "median_abs_relative_change_percent": float(np.median(relative)),
        "p95_abs_relative_change_percent": float(np.quantile(relative, 0.95)),
        "max_abs_relative_change_percent": float(relative.max()),
        "fraction_gt_1pct": float(np.mean(relative > 1.0)),
        "fraction_gt_5pct": float(np.mean(relative > 5.0)),
        "mean_abs_delta_log10": float(np.abs(delta).mean()),
    }


def load_checkpoints(checkpoint_root: Path) -> list[tuple[dict, Path]]:
    records = []
    for seed in SEEDS:
        directory = checkpoint_root / f"seed{seed}"
        if not directory.is_dir():
            directory = checkpoint_root / f"C2_nested_train__80k__seed{seed}"
        metrics_path = directory / "metrics.json"
        checkpoint = directory / "best_model.pth"
        if not metrics_path.is_file() or not checkpoint.is_file():
            raise FileNotFoundError(f"Incomplete checkpoint directory: {directory}")
        records.append((json.loads(metrics_path.read_text(encoding="utf-8")), checkpoint))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--histories", type=int, default=5)
    parser.add_argument("--rng-seed", type=int, default=20260904)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    if args.cache.is_file():
        raw_all = torch.load(args.cache, map_location="cpu", weights_only=False)
    else:
        raw_all = load_and_process_dataset(str(args.test_dir), task_type="chiN")
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(raw_all, args.cache)

    selected = np.linspace(0, len(raw_all) - 1, min(args.samples, len(raw_all)), dtype=int)
    raw = [raw_all[int(i)] for i in selected]
    rng = np.random.default_rng(args.rng_seed)
    alternatives = []
    history_counts = []
    for graph in raw:
        orders = valid_orders(graph)
        original = tuple(range(len(orders[0])))
        if original not in orders:
            raise AssertionError("Stored order is not a valid generator history")
        candidates = [order for order in orders if order != original]
        take = min(args.histories - 1, len(candidates))
        chosen = rng.choice(len(candidates), size=take, replace=False) if take else []
        alternatives.append([relabel_to_history(graph, candidates[int(i)]) for i in chosen])
        history_counts.append(len(orders))

    cfgs = load_checkpoints(args.checkpoint_root)
    base_data = source.build_wrapped_dataset(raw, cfgs[0][0])
    rounds = [
        source.build_wrapped_dataset([alternatives[i][r] for i in range(len(raw))], cfgs[0][0])
        for r in range(min(len(x) for x in alternatives))
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows = []
    for cfg, ckpt in cfgs:
        model = source.build_model(cfg, base_data, device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        base = predict(model, base_data, device, args.batch_size)
        alt = np.stack([predict(model, x, device, args.batch_size) for x in rounds])
        rows.append({
            "seed": int(cfg["seed"]),
            **metrics(np.tile(base, len(rounds)), alt.reshape(-1)),
        })
        print(rows[-1], flush=True)

    with (args.output_dir / "per_checkpoint_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mean_row = {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
        if key != "seed"
    }
    payload = {
        "protocol": (
            "Each graph retains the original contiguous physical-node prefix and unchanged padding; "
            "alternatives are valid sequential tree-growth orders only."
        ),
        "test_source": "seed43 independent 2k",
        "sample_indices": selected.tolist(),
        "n_graphs": len(raw),
        "histories_per_graph": 1 + len(rounds),
        "valid_history_order_count": sorted(set(history_counts)),
        "rng_seed": args.rng_seed,
        "per_checkpoint": rows,
        "mean_over_five_checkpoints": mean_row,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
