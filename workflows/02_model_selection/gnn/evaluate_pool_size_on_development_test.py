#!/usr/bin/env python3
"""Evaluate frozen pool-size checkpoints on the shared 2k development test.

This is inference only: it does not retrain models or overwrite their validation
artifacts.  The shared leakage-free 2k set is intentionally recorded as a
development-test benchmark because its results are used to draw the learning
curve and must not be presented as the final untouched test set.
"""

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
GNN_ROOT = ROOT / "results/source_data/model_selection/gnn"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "workflows/02_model_selection/supplementary_confirmation"))

from src.models.gnn_validation_worker import evaluate
import train_single_chin_supplementary_confirmation as source
from src.data_utils import load_and_process_dataset


RUN_ROOT = GNN_ROOT / "training_pool_size_80k/runs_10k_to_100k_validation_only"
TEST_DIR = ROOT / "data/datasets/n_test_2k_leakage_free_seed42"
OUTPUT_ROOT = RUN_ROOT / "development_test_2k_seed42"


def _run_records(config_dir: Path, run_dir: Path) -> list[tuple[dict, Path]]:
    records: list[tuple[dict, Path]] = []
    for config_path in sorted(config_dir.glob("pool_size__*__seed*.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        checkpoint_dir = run_dir / config["run_id"]
        if not (checkpoint_dir / "best_model.pth").is_file():
            raise FileNotFoundError(checkpoint_dir / "best_model.pth")
        records.append((config, checkpoint_dir))
    if len(records) != 50:
        raise RuntimeError(f"Expected 50 frozen checkpoints, found {len(records)}")
    return records


def _summarize(rows: list[dict], summary_path: Path) -> None:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["pool_size"]), []).append(row)
    summary = []
    for pool_size in sorted(grouped):
        items = grouped[pool_size]
        if len(items) != 5:
            raise RuntimeError(f"Pool {pool_size} has {len(items)} results, expected 5")
        scores = [float(item["development_test_mape_percent"]) for item in items]
        summary.append({
            "pool_size": pool_size,
            "pool_size_label": f"{pool_size // 1000}k",
            "n_seeds": len(items),
            "development_test_mape_mean_percent": mean(scores),
            "development_test_mape_sd_percent": stdev(scores),
            "development_test_mape_per_seed_percent": json.dumps(scores),
        })
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    records = _run_records(args.run_root / "configs", args.run_root / "runs")
    args.output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # All pool-size runs are S01, so one shared, identically wrapped test set is
    # sufficient and guarantees every point is evaluated on exactly these samples.
    reference_config = records[0][0]
    test_source = load_and_process_dataset(str(args.test_dir), task_type="chiN")
    test_data = source.build_wrapped_dataset(test_source, reference_config)
    loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    rows = []
    for config, checkpoint_dir in records:
        output_path = args.output_root / f"{config['run_id']}.json"
        if output_path.exists():
            rows.append(json.loads(output_path.read_text(encoding="utf-8")))
            continue
        model = source.build_model(config, test_data, device)
        model.load_state_dict(torch.load(checkpoint_dir / "best_model.pth", map_location=device, weights_only=True))
        _, _, metrics = evaluate(model, loader, device)
        row = {
            "run_id": config["run_id"],
            "seed": int(config["seed"]),
            "pool_size": int(config["pool_size"]),
            "train_size": int(config["train_size"]),
            "validation_size": int(config["validation_size"]),
            "checkpoint": str(checkpoint_dir / "best_model.pth"),
            "development_test_dir": str(args.test_dir),
            "development_test_mape_percent": float(metrics["MAPE"]),
            "development_test_rmse": float(metrics["RMSE"]),
            "development_test_mae": float(metrics["MAE"]),
            "development_test_r2": float(metrics["R²"]),
        }
        output_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
        rows.append(row)
        print(f"{config['run_id']}: {row['development_test_mape_percent']:.4f}%", flush=True)

    _summarize(rows, args.output_root / "summary" / "training_pool_size_development_test_summary.csv")
    (args.output_root / "protocol.json").write_text(json.dumps({
        "purpose": "shared development-test learning curve for Figure 6(f)",
        "development_test_dir": str(args.test_dir),
        "n_test_samples": len(test_data),
        "n_checkpoints": len(records),
        "inference_only": True,
        "final_test_status": "not available; a new untouched final test set is required",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
