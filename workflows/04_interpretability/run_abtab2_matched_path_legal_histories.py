#!/usr/bin/env python3
"""Evaluate five-block matched-path counterfactuals across all valid growth histories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(ROOT)]

from experiment_support import (  # noqa: E402
    blocks_for,
    build_model,
    legal_growth_orders,
    make_five_block_graph,
    path_concepts,
    unique_assignments,
)

DEFAULT_RUN = ROOT / "checkpoints/gnn/seed202601"
DEFAULT_OUT = ROOT / "data/interpretability/legal_histories"


def infer_layers(model, graphs, device: torch.device, batch_size: int) -> list[np.ndarray]:
    output: list[list[np.ndarray]] = [[] for _ in range(6)]
    model.eval()
    with torch.no_grad():
        for data in DataLoader(graphs, batch_size=batch_size, shuffle=False):
            data = data.to(device)
            enc = model.encoder
            counts = (data.ptr[1:] - data.ptr[:-1]).tolist()
            x = torch.cat([enc.node_embedding[:n] for n in counts])
            output[0].append(global_mean_pool(x, data.batch).cpu().numpy())
            for idx, conv in enumerate(enc.gine.convs):
                x = conv(x, data.edge_index, edge_attr=enc.gine.edge_lin[idx](data.edge_attr))
                if idx != len(enc.gine.convs) - 1:
                    x = enc.gine.relu(x)
                output[idx + 1].append(global_mean_pool(x, data.batch).cpu().numpy())
    return [np.concatenate(items) for items in output]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    metrics_path = args.run_dir / "metrics.json"
    config = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    model = build_model(config, device)
    model.load_state_dict(
        torch.load(args.run_dir / "best_model.pth", map_location=device, weights_only=True)
    )
    model.eval()

    assignments_rows: list[dict] = []
    pair_rows: list[dict] = []
    stability_rows: list[dict] = []
    group = 0
    for fa in np.round(np.linspace(0.1, 0.9, 9), 2):
        for rho in (0.5, 1.0, 2.0, 5.0, 10.0):
            assignments = unique_assignments(float(fa), rho)
            histories = legal_growth_orders(blocks_for(float(fa), rho))
            means, concepts = [], []
            for a_idx, assignment in enumerate(assignments):
                graphs = [
                    make_five_block_graph(float(fa), rho, assignment, order)
                    for order in histories
                ]
                layers = infer_layers(model, graphs, device, args.batch_size)
                # Apply the regression head directly to the pooled final GINE layer embeddings.
                with torch.no_grad():
                    preds = (
                        model.decoder(torch.as_tensor(layers[5], device=device))
                        .detach()
                        .cpu()
                        .numpy()
                        .reshape(-1)
                    )
                means.append([x.mean(axis=0) for x in layers])
                concepts.append(path_concepts(float(fa), rho, assignment))
                rel = np.abs(10.0 ** (preds - preds.mean()) - 1.0) * 100.0
                stability_rows.append({
                    "group": group,
                    "f_A": float(fa),
                    "rho": rho,
                    "assignment": a_idx,
                    "n_legal_histories": len(histories),
                    "prediction_mean_log10": float(preds.mean()),
                    "prediction_sd_log10": float(preds.std()),
                    "prediction_range_log10": float(preds.max() - preds.min()),
                    "mean_abs_relative_to_history_mean_percent": float(rel.mean()),
                    "max_abs_relative_to_history_mean_percent": float(rel.max()),
                })
                assignments_rows.append({
                    "group": group,
                    "f_A": float(fa),
                    "rho": rho,
                    "assignment": a_idx,
                    "n_legal_histories": len(histories),
                    **{
                        f"embedding_L{layer}": json.dumps(
                            means[-1][layer].tolist(), separators=(",", ":")
                        )
                        for layer in range(6)
                    },
                })
            for left in range(len(assignments)):
                for right in range(left + 1, len(assignments)):
                    pair_rows.append({
                        "group": group,
                        "i": left,
                        "j": right,
                        "concept": float(np.linalg.norm(concepts[left] - concepts[right])),
                        **{
                            f"embedding_L{layer}": float(
                                np.linalg.norm(means[left][layer] - means[right][layer])
                            )
                            for layer in range(6)
                        },
                    })
            group += 1
            print(f"completed {group}/45", flush=True)

    pairs = pd.DataFrame(pair_rows)
    summary = [
        {
            "layer": layer,
            "n_pairs": len(pairs),
            "spearman_mean_embedding_vs_RPA_path": (
                float("nan")
                if np.ptp(pairs[f"embedding_L{layer}"].to_numpy()) == 0
                else float(spearmanr(pairs[f"embedding_L{layer}"], pairs.concept).statistic)
            ),
        }
        for layer in range(6)
    ]
    stability_df = pd.DataFrame(stability_rows)
    pd.DataFrame(assignments_rows).to_csv(
        args.output_dir / "matched_path_history_mean_embeddings.csv", index=False
    )
    pairs.to_csv(args.output_dir / "matched_path_legal_history_pairs.csv", index=False)
    stability_df.to_csv(args.output_dir / "matched_path_legal_history_stability.csv", index=False)
    payload = {
        "checkpoint": str(args.run_dir),
        "history_definition": "all node orders satisfying the generator's sequential tree-growth rule",
        "n_conditions": 45,
        "summary": summary,
        "prediction_stability": {
            "mean_abs_relative_percent": float(
                stability_df.mean_abs_relative_to_history_mean_percent.mean()
            ),
            "p95_max_abs_relative_percent": float(
                stability_df.max_abs_relative_to_history_mean_percent.quantile(0.95)
            ),
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
