#!/usr/bin/env python3
"""Evaluate nested-scaling MLP checkpoints on the shared 2,000-sample development set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[3]
MLP_ROOT = ROOT / "results/source_data/model_selection/mlp"
STUDY_ROOT = MLP_ROOT / "training_size_nested_80k_common_val_seed42"
RUN_ROOT = STUDY_ROOT / "runs_nested_8k_to_72k"
JOINT_ROOT = MLP_ROOT / "joint_selected_configuration"
BUNDLED_CHECKPOINTS = ROOT / "checkpoints/mlp"
TEST_SOURCE = ROOT / "data/datasets/n_test_2k_leakage_free_seed42"
TEST_CSV = MLP_ROOT / "final_test_evaluation/test_descriptor_matrix.csv"
OUTPUT_ROOT = STUDY_ROOT / "development_evaluation_seed42"
PREDICTION_DIR = OUTPUT_ROOT / "predictions"
SEEDS = (202601, 202602, 202603, 202604, 202605)
TRAIN_SIZES_K = tuple(range(8, 81, 8))

sys.path.insert(0, str(ROOT))
from src.models.mlp_validation_worker import MLP  # noqa: E402


def metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    y_true = 10.0 ** y_true_log
    y_pred = 10.0 ** y_pred_log
    relative = np.abs(y_pred - y_true) / np.clip(np.abs(y_true), 1e-12, None) * 100.0
    return {
        "evaluation_mape_percent": float(relative.mean()),
        "evaluation_relative_error_p95_percent": float(np.percentile(relative, 95)),
        "evaluation_rmse_log10": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "evaluation_mae_log10": float(mean_absolute_error(y_true_log, y_pred_log)),
        "evaluation_r2_log10": float(r2_score(y_true_log, y_pred_log)),
        "evaluation_rmse_raw": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "evaluation_mae_raw": float(mean_absolute_error(y_true, y_pred)),
        "evaluation_r2_raw": float(r2_score(y_true, y_pred)),
    }


def checkpoint_for(run_root: Path, train_size_k: int, seed: int) -> tuple[Path, str]:
    if train_size_k == 80:
        joint_ckpt = JOINT_ROOT / "checkpoints" / f"joint_selected__seed{seed}.pt"
        if joint_ckpt.is_file():
            return joint_ckpt, "reused frozen full-80k joint-selected checkpoint"
        return (
            BUNDLED_CHECKPOINTS / f"seed{seed}" / "model.pt",
            "reused frozen full-80k joint-selected checkpoint",
        )
    return (
        run_root / "checkpoints" / f"nested_train__{train_size_k}k__seed{seed}.pt",
        "strict nested-prefix training-size checkpoint",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--test-csv", type=Path, default=TEST_CSV)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    run_root = args.run_root
    output_root = args.output_root
    prediction_dir = output_root / "predictions"

    status = json.loads((run_root / "status.json").read_text(encoding="utf-8"))
    if status["completed"] != 45 or status["failed"]:
        raise RuntimeError(f"Nested training is incomplete: {status}")
    test = pd.read_csv(args.test_csv)
    if len(test) != 2000 or test["sample_id"].nunique() != 2000:
        raise ValueError("Expected 2,000 unique seed42 development-evaluation samples.")
    output_root.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows: list[dict] = []

    for train_size_k in TRAIN_SIZES_K:
        for seed in SEEDS:
            checkpoint, source_role = checkpoint_for(run_root, train_size_k, seed)
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            features = list(payload["features"])
            x = test[features].to_numpy(np.float32)
            x = (
                x - np.asarray(payload["scaler_mean"], dtype=np.float32)
            ) / np.asarray(payload["scaler_scale"], dtype=np.float32)
            y_true_log = test["log10_chiN_star"].to_numpy(np.float32)
            model = MLP(
                len(features),
                int(payload["hidden_dim"]),
                int(payload["depth"]),
                float(payload["dropout"]),
            )
            model.load_state_dict(payload["model_state_dict"])
            model.to(device).eval()
            with torch.no_grad():
                y_pred_log = model(torch.from_numpy(x).to(device)).cpu().numpy().ravel()
            experiment_id = f"nested_train__{train_size_k}k__seed{seed}"
            rows.append(
                {
                    "experiment_id": experiment_id,
                    "train_size_k": train_size_k,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "checkpoint_source_role": source_role,
                    "evaluation_source": str(TEST_SOURCE),
                    "evaluation_size": len(test),
                    **metrics(y_true_log, y_pred_log),
                }
            )
            np.savez(
                prediction_dir / f"{experiment_id}.npz",
                sample_id=test["sample_id"].astype(str).to_numpy(),
                y_true_log=y_true_log,
                y_pred_log=y_pred_log,
            )

    per_seed = pd.DataFrame(rows).sort_values(["train_size_k", "seed"])
    if len(per_seed) != 50 or per_seed["experiment_id"].nunique() != 50:
        raise RuntimeError("Expected exactly 50 nested-size evaluation records.")
    summary = (
        per_seed.groupby("train_size_k", as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            evaluation_mape_mean_percent=("evaluation_mape_percent", "mean"),
            evaluation_mape_sd_percent=("evaluation_mape_percent", "std"),
        )
        .sort_values("train_size_k")
    )
    per_seed.to_csv(output_root / "nested_training_size_seed42_per_seed.csv", index=False)
    summary.to_csv(output_root / "nested_training_size_seed42_summary.csv", index=False)
    (output_root / "protocol.json").write_text(
        json.dumps(
            {
                "role": "common development evaluation for the strict nested training-size ablation",
                "evaluation_source": str(TEST_SOURCE),
                "evaluation_size": 2000,
                "train_sizes_k": list(TRAIN_SIZES_K),
                "seeds": list(SEEDS),
                "checkpoint_selection": "the same fixed 20k validation fold for every size and seed",
                "final_test_excluded": "n_test_2k_leakage_free_seed43_independent",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
