#!/usr/bin/env python3
"""Evaluate frozen five-layer GNN checkpoints and summarize in-domain test metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "workflows/02_model_selection/supplementary_confirmation"))

import train_single_chin_supplementary_confirmation as source  # noqa: E402
from src.data_utils import load_and_process_dataset  # noqa: E402
from src.models.gnn_validation_worker import evaluate  # noqa: E402


MODEL_ROOT = ROOT / "checkpoints/gnn"
TEST_DIR = ROOT / "data/datasets/n_test_2k_leakage_free_seed43_independent"
OUTPUT_ROOT = ROOT / "results/source_data/in_domain/gnn"


def load_records(model_root: Path) -> list[tuple[dict, Path]]:
    records = []
    candidates = sorted(model_root.glob("seed20*"))
    if not candidates:
        candidates = sorted(model_root.glob("pool_size__100k__seed20*"))
    for checkpoint_dir in candidates:
        checkpoint = checkpoint_dir / "best_model.pth"
        metrics_path = checkpoint_dir / "metrics.json"
        if not checkpoint.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(f"Incomplete checkpoint directory: {checkpoint_dir}")
        records.append((json.loads(metrics_path.read_text(encoding="utf-8")), checkpoint))
    if len(records) != 5:
        raise RuntimeError(f"Expected 5 GNN checkpoints, found {len(records)}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Evaluate one seed only; useful for resumable CPU inference.",
    )
    args = parser.parse_args()

    records = load_records(args.model_root)
    if args.seed is not None:
        records = [
            (config, checkpoint)
            for config, checkpoint in records
            if int(config["seed"]) == args.seed
        ]
        if len(records) != 1:
            raise ValueError(f"No unique GNN checkpoint for seed {args.seed}")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.output_root.mkdir(parents=True, exist_ok=True)

    reference_config = records[0][0]
    dataset_cache = args.output_root / "test_data_chiN.pt"
    if dataset_cache.is_file():
        test_source = torch.load(dataset_cache, map_location="cpu", weights_only=False)
    else:
        test_source = load_and_process_dataset(str(args.test_dir), task_type="chiN")
        torch.save(test_source, dataset_cache)
    test_data = source.build_wrapped_dataset(test_source, reference_config)
    loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    rows = []
    for config, checkpoint in records:
        output_path = args.output_root / f"{config['run_id']}.json"
        prediction_path = args.output_root / f"{config['run_id']}_predictions.npz"
        if output_path.is_file():
            row = json.loads(output_path.read_text(encoding="utf-8"))
            if row.get("test_dir") == str(args.test_dir) and prediction_path.is_file():
                rows.append(row)
                print(f"reuse {row['run_id']}: MAPE={row['mape_percent']:.6f}%", flush=True)
                continue
        model = source.build_model(config, test_data, device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        pred_log, true_log, metrics = evaluate(model, loader, device)
        np.savez_compressed(prediction_path, y_pred_log=pred_log, y_true_log=true_log)
        row = {
            "run_id": config["run_id"],
            "seed": int(config["seed"]),
            "checkpoint": str(checkpoint),
            "test_dir": str(args.test_dir),
            "mape_percent": float(metrics["MAPE"]),
            "rmse": float(metrics["RMSE"]),
            "mae": float(metrics["MAE"]),
            "r2": float(metrics["R\u00b2"]),
        }
        output_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        rows.append(row)
        print(f"{row['run_id']}: MAPE={row['mape_percent']:.6f}%", flush=True)

    if args.seed is not None:
        return
    scores = [row["mape_percent"] for row in rows]
    summary = {
        "purpose": "inference only on independent leakage-free seed43 test set",
        "test_dir": str(args.test_dir),
        "n_test_samples": len(test_data),
        "n_checkpoints": len(rows),
        "device": str(device),
        "mape_mean_percent": mean(scores),
        "mape_sd_percent": stdev(scores),
        "mape_per_seed_percent": scores,
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_root / "per_seed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
