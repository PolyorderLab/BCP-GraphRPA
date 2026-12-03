#!/usr/bin/env python3
"""Joint-selected frozen MLP extrapolation evaluation on 6--10-block architectures.

This script only extracts the already-defined descriptors and runs inference.
It neither trains nor fine-tunes a model, and OOD labels are used only after
predictions have been made to compute the reported metrics.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[3]
MLP_WORKFLOW = ROOT / "workflows/02_model_selection/mlp"
OOD_DIR = ROOT / "data/datasets/6to10blocks_500_each"
CHECKPOINT_DIR = ROOT / "checkpoints/mlp"
LEGACY_CHECKPOINT_DIR = ROOT / "results/source_data/model_selection/mlp/joint_selected_configuration/checkpoints"
OUT_DIR = ROOT / "results/source_data/block_extrapolation/mlp"
# Reuse the fixed OOD descriptors created before inference; no OOD labels enter
# the model or any selection step.
DESCRIPTOR_CSV = OUT_DIR / "ood_6to10_descriptor_matrix.csv"
FEATURES = ["SLE", "r_deg", "CV_arm", "n_leaves", "M_AB", "IR", "D_f", "ISC", "CAF", "tau_mean", "f_A"]
SEEDS = (202601, 202602, 202603, 202604, 202605)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MLP_WORKFLOW))
from src.models.mlp_validation_worker import MLP  # noqa: E402
from analyze_descriptors import _record_from_yml  # noqa: E402
from polymer_descriptors import DESCRIPTOR_NAMES  # noqa: E402


def block_count(sample_id: str) -> int:
    match = re.fullmatch(r"(\d+)blocks_sample_\d+", sample_id)
    if not match:
        raise ValueError(f"Cannot determine block count from sample ID {sample_id!r}")
    return int(match.group(1))


def metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    y_true, y_pred = 10.0 ** y_true_log, 10.0 ** y_pred_log
    return {
        "MAPE_percent": float((np.abs(y_pred - y_true) / np.clip(np.abs(y_true), 1e-12, None) * 100.0).mean()),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def validate_ood(frame: pd.DataFrame) -> np.ndarray:
    counts = frame["sample_id"].map(block_count).to_numpy(dtype=np.int64)
    expected = {count: 500 for count in range(6, 11)}
    observed = {count: int((counts == count).sum()) for count in range(6, 11)}
    if len(frame) != 2500 or observed != expected:
        raise RuntimeError(f"Expected frozen 2,500-sample OOD manifest {expected}, found {observed} (n={len(frame)})")
    if not np.isfinite(frame[[*FEATURES, "log10_chiN_star"]].to_numpy(dtype=float)).all():
        raise ValueError("OOD descriptor matrix contains non-finite values.")
    return counts


def extract_ood_descriptors() -> pd.DataFrame:
    """Extract sample YAMLs only; the directory also has generation_summary.yml."""
    paths = sorted(OOD_DIR.glob("[6-9]blocks_sample_*.yml")) + sorted(OOD_DIR.glob("10blocks_sample_*.yml"))
    if len(paths) != 2500:
        raise RuntimeError(f"Expected 2,500 OOD sample YAML files, found {len(paths)}")
    print(f"Extracting OOD descriptors: {len(paths)} sample YAML files with 8 workers", flush=True)
    with ProcessPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(_record_from_yml, map(str, paths), chunksize=100))
    return pd.DataFrame(rows, columns=["sample_id", *DESCRIPTOR_NAMES, "chiN_star", "log10_chiN_star"])


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DESCRIPTOR_CSV.exists():
        extract_ood_descriptors().to_csv(DESCRIPTOR_CSV, index=False)
    ood = pd.read_csv(DESCRIPTOR_CSV)
    counts = validate_ood(ood)
    x_raw = ood[FEATURES].to_numpy(dtype=np.float32)
    y_true_log = ood["log10_chiN_star"].to_numpy(dtype=np.float32)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    per_seed_rows, per_block_rows = [], []

    for seed in SEEDS:
        bundled = CHECKPOINT_DIR / f"seed{seed}/model.pt"
        checkpoint = bundled if bundled.exists() else LEGACY_CHECKPOINT_DIR / f"joint_selected__seed{seed}.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        x = ((x_raw - np.asarray(payload["scaler_mean"], dtype=np.float32)) /
             np.asarray(payload["scaler_scale"], dtype=np.float32)).astype(np.float32)
        model = MLP(len(FEATURES), payload["hidden_dim"], payload["depth"], payload["dropout"])
        model.load_state_dict(payload["model_state_dict"])
        model.to(device).eval()
        with torch.no_grad():
            y_pred_log = model(torch.from_numpy(x).to(device)).cpu().numpy().ravel()
        y_true, y_pred = 10.0 ** y_true_log, 10.0 ** y_pred_log
        absolute = np.abs(y_pred - y_true)
        ape = absolute / np.clip(np.abs(y_true), 1e-12, None) * 100.0
        np.savez(OUT_DIR / f"seed{seed}_ood_predictions.npz", sample_id=ood["sample_id"].to_numpy(),
                 block_count=counts, y_true_log=y_true_log, y_pred_log=y_pred_log,
                 y_true=y_true, y_pred=y_pred, abs_error=absolute, ape_percent=ape)
        overall = {"seed": seed, "checkpoint": str(checkpoint), "n_samples": len(ood), **metrics(y_true_log, y_pred_log)}
        per_seed_rows.append(overall)
        for count in range(6, 11):
            mask = counts == count
            per_block_rows.append({"seed": seed, "block_count": count, "n_samples": int(mask.sum()),
                                   **metrics(y_true_log[mask], y_pred_log[mask])})
        print(f"seed {seed}: MAPE={overall['MAPE_percent']:.4f}%, RMSE={overall['RMSE']:.4f}, "
              f"MAE={overall['MAE']:.4f}, R2={overall['R2']:.6f}", flush=True)

    write_csv(OUT_DIR / "per_seed_overall_metrics.csv", per_seed_rows)
    write_csv(OUT_DIR / "per_seed_per_block_metrics.csv", per_block_rows)
    metric_names = ("MAPE_percent", "RMSE", "MAE", "R2")
    summary_rows = []
    for count in ["all", *range(6, 11)]:
        rows = per_seed_rows if count == "all" else [row for row in per_block_rows if row["block_count"] == count]
        summary_rows.append({"block_count": count, "n_samples_per_seed": int(rows[0]["n_samples"]),
                             **{f"{name}_mean": float(np.mean([row[name] for row in rows])) for name in metric_names},
                             **{f"{name}_sd": float(np.std([row[name] for row in rows], ddof=1)) for name in metric_names}})
    write_csv(OUT_DIR / "five_seed_summary_overall_and_per_block.csv", summary_rows)
    protocol = {
        "ood_source_dir": str(OOD_DIR), "descriptor_matrix": str(DESCRIPTOR_CSV),
        "block_counts": [6, 7, 8, 9, 10], "samples_per_block": 500, "total_samples": len(ood),
        "checkpoints": [row["checkpoint"] for row in per_seed_rows], "n_checkpoints": len(SEEDS),
        "formal_configuration": {"batch_size": 256, "lr": 0.0005, "hidden_dim": 256,
                                 "depth": 3, "dropout": 0.0, "weight_decay": 1e-5},
        "inference_only": True, "retraining": False, "fine_tuning": False,
        "ood_labels_used_for_model_selection_or_calibration": False,
        "aggregation": "mean and sample SD (ddof=1) of the five frozen-checkpoint metrics",
    }
    (OUT_DIR / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
