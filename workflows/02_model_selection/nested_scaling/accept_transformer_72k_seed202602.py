#!/usr/bin/env python3
"""Promote the completed 200-epoch confirmation run for the 72,000-sample Transformer replicate (seed 202602)."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[3]
STUDY_ROOT = ROOT / "results/source_data/model_selection/nested_scaling/transformer"
CANONICAL = STUDY_ROOT / "training/runs/72k/seed202602"
CONFIRMATION = STUDY_ROOT / "diagnostics/72k_seed202602_epoch200/run"
ARCHIVE = STUDY_ROOT / "diagnostics/72k_seed202602_epoch120_original"
AUDIT = STUDY_ROOT / "diagnostics/72k_seed202602_replacement.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=STUDY_ROOT)
    args = parser.parse_args()

    study_root = args.study_root
    canonical = study_root / "training/runs/72k/seed202602"
    confirmation = study_root / "diagnostics/72k_seed202602_epoch200/run"
    archive = study_root / "diagnostics/72k_seed202602_epoch120_original"
    audit_path = study_root / "diagnostics/72k_seed202602_replacement.json"

    old_metrics = read_json(canonical / "metrics.json") if canonical.exists() else read_json(archive / "metrics.json")
    new_metrics = read_json(confirmation / "metrics.json")

    if canonical.exists() and not archive.exists():
        shutil.copytree(canonical, archive)
    if canonical.exists():
        shutil.rmtree(canonical)
    shutil.copytree(confirmation, canonical)
    source_snapshot = archive / "source_snapshot"
    if source_snapshot.exists() and not (canonical / "source_snapshot").exists():
        shutil.copytree(source_snapshot, canonical / "source_snapshot")

    metrics_path = canonical / "metrics.json"
    metrics = read_json(metrics_path)
    metrics["run_name"] = "72k__seed202602"
    metrics["replacement_source"] = str(confirmation)
    metrics["replacement_reason"] = "the 120-epoch run was still converging; accepted the complete 200-epoch confirmation"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    config_path = canonical / "run_config.json"
    config = read_json(config_path)
    config["output_dir"] = str(canonical)
    config["run_name"] = "72k__seed202602"
    config["accepted_epoch200_confirmation"] = True
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    audit = {
        "status": "accepted_after_completion_audit",
        "size_k": 72,
        "seed": 202602,
        "reason": "best epoch moved from 114/120 to 199/200 and validation MAPE improved materially",
        "original_run_archive": str(archive),
        "replacement_source": str(confirmation),
        "canonical_replacement": str(canonical),
        "original_epochs": old_metrics["epochs_completed"],
        "original_best_epoch": old_metrics["best_epoch"],
        "original_validation_MAPE": old_metrics["validation_MAPE"],
        "replacement_epochs": new_metrics["epochs_completed"],
        "replacement_best_epoch": new_metrics["best_epoch"],
        "replacement_validation_MAPE": new_metrics["validation_MAPE"],
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    per_run = []
    for size_dir in sorted((study_root / "training/runs").glob("*k"), key=lambda p: int(p.name[:-1])):
        size_k = int(size_dir.name[:-1])
        for seed_dir in sorted(size_dir.glob("seed*")):
            payload = read_json(seed_dir / "metrics.json")
            per_run.append({
                "size_k": size_k,
                "seed": int(seed_dir.name.removeprefix("seed")),
                "train_count": payload["train_count"],
                "validation_count": payload["validation_count"],
                "validation_MAPE": payload["validation_MAPE"],
                "validation_RMSE": payload["validation_RMSE"],
                "best_epoch": payload["best_epoch"],
                "best_val_loss": payload["best_val_loss"],
                "run_dir": str(seed_dir.resolve()),
            })

    summary_dir = study_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    per_run_path = summary_dir / "validation_per_run.csv"
    with per_run_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_run[0]))
        writer.writeheader()
        writer.writerows(per_run)

    summary = []
    for size_k in sorted({row["size_k"] for row in per_run}):
        values = [float(row["validation_MAPE"]) for row in per_run if row["size_k"] == size_k]
        summary.append({
            "size_k": size_k,
            "n": len(values),
            "validation_MAPE_mean": mean(values),
            "validation_MAPE_sd": stdev(values),
            "validation_MAPE_sem": stdev(values) / len(values) ** 0.5,
        })
    summary_path = summary_dir / "validation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    print(json.dumps({"audit": str(audit_path), "summary": str(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
