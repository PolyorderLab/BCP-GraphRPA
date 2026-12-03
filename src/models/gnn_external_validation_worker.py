#!/usr/bin/env python3
"""Train a GNN nested-subset run against an external development validation split."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "workflows/02_model_selection/supplementary_confirmation"))

from src.models.gnn_validation_worker import evaluate, load_cached_development_data, set_seed
import train_single_chin_supplementary_confirmation as source


def main() -> None:
    """Parse CLI arguments, train the GNN worker, and write validation metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--train-indices", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(int(cfg["seed"]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    indices = np.load(args.train_indices)["train_index"]
    cache_dir = Path(cfg["dataset_cache_dir"])
    source_data = load_cached_development_data(cfg["train_data_dir"], cache_dir)
    validation_source = load_cached_development_data(cfg["validation_data_dir"], cache_dir)
    train_data = source.build_wrapped_dataset(Subset(source_data, indices), cfg)
    validation_data = source.build_wrapped_dataset(validation_source, cfg)

    generator = torch.Generator()
    generator.manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(
        train_data,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
    )

    model = source.build_model(cfg, train_data, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    criterion = nn.MSELoss()
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    minimum_epochs = int(cfg.get("minimum_epochs", 0))
    checkpoint = args.output_dir / "best_model.pth"
    started = time.time()

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        train_total = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), batch.y)
            loss.backward()
            optimizer.step()
            train_total += float(loss.item()) * batch.num_graphs

        model.eval()
        validation_total = 0.0
        with torch.no_grad():
            for batch in validation_loader:
                batch = batch.to(device)
                loss = criterion(model(batch), batch.y)
                validation_total += float(loss.item()) * batch.num_graphs
        train_loss = train_total / len(train_data)
        validation_loss = validation_total / len(validation_data)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
        )
        scheduler.step(validation_loss)
        if validation_loss < best:
            best, best_epoch, stale = validation_loss, epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if (
                epoch >= minimum_epochs
                and stale >= int(cfg.get("early_stopping_patience", 30))
            ):
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    pred_log, true_log, metrics = evaluate(model, validation_loader, device)
    np.savez_compressed(
        args.output_dir / "development_validation_predictions.npz",
        y_pred_log=pred_log,
        y_true_log=true_log,
    )
    (args.output_dir / "loss_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    result = {
        **cfg,
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "best_development_validation_mse_log10": best,
        "development_validation_mape_percent": float(metrics["MAPE"]),
        "development_validation_rmse": float(metrics["RMSE"]),
        "development_validation_mae": float(metrics["MAE"]),
        "development_validation_r2": float(metrics["R²"]),
        "elapsed_seconds": time.time() - started,
        "development_validation_accessed_during_training": True,
        "final_test_accessed": False,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "run_id": cfg["run_id"],
                "development_validation_mape_percent": result[
                    "development_validation_mape_percent"
                ],
                "best_epoch": best_epoch,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
