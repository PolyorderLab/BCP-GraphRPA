#!/usr/bin/env python3
"""Reproduce the five-block block-placement counterfactual experiment.

For each of 1,170 block-attribute assignments this script enumerates all 132
generator-valid growth histories, averages the six layer embeddings, computes
all 16,065 within-condition assignment pairs, and records every prediction.

Two RPA distances are compared with each layer's embedding distance. They are
kept separate because the separated-path correlations are O(1e-3) whereas k*
is O(1); an unscaled Euclidean norm over the concatenated vector would be set
almost entirely by |delta k*|.

* ``delta_kstar``: |k*_i - k*_j|, the shift of the instability wavenumber.
* ``delta_Ssep``: Euclidean distance between z-scored separated-path
  correlations [S_AA, S_BB, S_AB]^separated(k*); each component is standardized
  over all assignments, and components with zero variance are dropped.

``--summarize-only`` recomputes these pair tables and summaries from an
existing ``matched_path_history_mean_embeddings.csv`` without GNN inference.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool


HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
from experiment_support import (
    blocks_for,
    build_model,
    legal_growth_orders,
    make_five_block_graph,
    path_concepts,
    unique_assignments,
)

DEFAULT_RUN = CODE_ROOT / "checkpoints/gnn/seed202601"
DEFAULT_OUTPUT = CODE_ROOT / "data/mechanistic_interpretability/legal_histories"
DEFAULT_GRID_METRICS = CODE_ROOT / "data/mechanistic_interpretability/rpa/abtab2_grid_metrics.csv"
S_COLUMNS = ("S_AA_separated", "S_BB_separated", "S_AB_separated")
DISTANCES = ("delta_kstar", "delta_Ssep")
N_LAYERS = 6


def standardized_ssep(assignments: pd.DataFrame) -> np.ndarray:
    """Z-score each separated-path correlation over all assignments."""
    values = assignments[list(S_COLUMNS)].to_numpy(dtype=float)
    scale = values.std(axis=0, ddof=1)
    keep = scale > 0
    return (values[:, keep] - values[:, keep].mean(axis=0)) / scale[keep]


def pair_table(assignments: pd.DataFrame, embeddings: list[np.ndarray]) -> pd.DataFrame:
    """All within-condition assignment pairs with RPA and embedding distances."""
    ssep = standardized_ssep(assignments)
    kstar = assignments["q_star"].to_numpy(dtype=float)
    rows: list[dict] = []
    for group, members in assignments.groupby("group", sort=True).indices.items():
        for left, right in itertools.combinations(members, 2):
            rows.append({
                "group": int(group),
                "i": int(assignments["assignment"].iat[left]),
                "j": int(assignments["assignment"].iat[right]),
                "delta_kstar": float(abs(kstar[left] - kstar[right])),
                "delta_Ssep": float(np.linalg.norm(ssep[left] - ssep[right])),
                **{
                    f"embedding_L{layer}": float(
                        np.linalg.norm(embeddings[layer][left] - embeddings[layer][right])
                    )
                    for layer in range(N_LAYERS)
                },
            })
    return pd.DataFrame(rows)


def _spearman(x: pd.Series, y: pd.Series) -> float:
    # Layer 0 is the same positional table for every graph, so its distance
    # is constant and the rank correlation is undefined.
    if np.ptp(x.to_numpy()) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def layer_summary(pairs: pd.DataFrame) -> list[dict]:
    return [
        {
            "layer": layer,
            "n_pairs": len(pairs),
            **{
                f"spearman_vs_{distance}": _spearman(pairs[f"embedding_L{layer}"], pairs[distance])
                for distance in DISTANCES
            },
        }
        for layer in range(N_LAYERS)
    ]


def cell_metrics(pairs: pd.DataFrame, assignments: pd.DataFrame, layer: int = 5) -> pd.DataFrame:
    """Per-(f_A, rho) Spearman correlations at one layer for both RPA distances."""
    cells = assignments.drop_duplicates("group").set_index("group")[["f_A", "rho"]]
    rows = []
    for group, subset in pairs.groupby("group", sort=True):
        for distance in DISTANCES:
            rows.append({
                "f_A": float(cells.at[group, "f_A"]),
                "rho": float(cells.at[group, "rho"]),
                "metric": f"matched_path_L{layer}_{distance}",
                "spearman": _spearman(subset[f"embedding_L{layer}"], subset[distance]),
                "n": len(subset),
            })
    return pd.DataFrame(rows)


def load_embeddings(assignments: pd.DataFrame) -> list[np.ndarray]:
    return [
        np.stack(assignments[f"embedding_L{layer}"].map(json.loads).to_numpy())
        for layer in range(N_LAYERS)
    ]


def write_summaries(
    output_dir: Path,
    assignments: pd.DataFrame,
    embeddings: list[np.ndarray],
    stability: pd.DataFrame,
    grid_metrics_path: Path,
    checkpoint: str,
    n_histories: int,
    n_prediction_rows: int,
) -> dict:
    pairs = pair_table(assignments, embeddings)
    pairs.to_csv(output_dir / "matched_path_legal_history_pairs.csv", index=False)
    cells = cell_metrics(pairs, assignments)
    cells.to_csv(output_dir / "matched_path_cell_metrics_L5.csv", index=False)
    if grid_metrics_path.is_file():
        grid = pd.read_csv(grid_metrics_path)
        grid = grid[~grid.metric.str.startswith("matched_path")]
        pd.concat([grid, cells], ignore_index=True).to_csv(grid_metrics_path, index=False)
    cell_summary = {
        distance: {
            "positive_cells": int((cells[cells.metric.str.endswith(distance)].spearman > 0).sum()),
            "cells_at_least_0p5": int((cells[cells.metric.str.endswith(distance)].spearman >= 0.5).sum()),
            "cells_at_least_0p7": int((cells[cells.metric.str.endswith(distance)].spearman >= 0.7).sum()),
            "median": float(cells[cells.metric.str.endswith(distance)].spearman.median()),
        }
        for distance in DISTANCES
    }
    payload = {
        "checkpoint": checkpoint,
        "history_definition": "all node orders satisfying the generator's sequential tree-growth rule",
        "distance_definitions": {
            "delta_kstar": "|k*_i - k*_j|",
            "delta_Ssep": "Euclidean distance of z-scored [S_AA, S_BB, S_AB]^separated(k*) "
                          "(standardized over all assignments; zero-variance components dropped)",
        },
        "n_conditions": int(assignments["group"].nunique()),
        "n_assignments": len(assignments),
        "n_histories_per_assignment": n_histories,
        "n_prediction_rows": n_prediction_rows,
        "summary": layer_summary(pairs),
        "final_layer_cell_summary": cell_summary,
        "prediction_stability": {
            "mean_abs_relative_percent": float(stability.mean_abs_relative_to_history_mean_percent.mean()),
            "p95_max_abs_relative_percent": float(
                stability.max_abs_relative_to_history_mean_percent.quantile(0.95)
            ),
            "max_abs_relative_percent": float(stability.max_abs_relative_to_history_mean_percent.max()),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8"
    )
    return payload


def infer_layers(model, graphs, device: torch.device, batch_size: int) -> list[np.ndarray]:
    output: list[list[np.ndarray]] = [[] for _ in range(6)]
    model.eval()
    with torch.no_grad():
        for data in DataLoader(graphs, batch_size=batch_size, shuffle=False):
            data = data.to(device)
            encoder = model.encoder
            counts = (data.ptr[1:] - data.ptr[:-1]).tolist()
            x = torch.cat([encoder.node_embedding[:count] for count in counts])
            # The layer-0 value is the mean of the same positional table for
            # every 33-node graph. Computing each mean directly avoids tiny
            # CUDA scatter-order noise that would create a spurious L0 rank.
            output[0].append(
                torch.stack([encoder.node_embedding[:count].mean(dim=0) for count in counts])
                .cpu().numpy()
            )
            for layer, convolution in enumerate(encoder.gine.convs):
                x = convolution(
                    x,
                    data.edge_index,
                    edge_attr=encoder.gine.edge_lin[layer](data.edge_attr),
                )
                if layer != len(encoder.gine.convs) - 1:
                    x = encoder.gine.relu(x)
                output[layer + 1].append(global_mean_pool(x, data.batch).cpu().numpy())
    return [np.concatenate(items) for items in output]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-conditions", type=int,
                        help="Development smoke test only; omit for the 45-condition paper run")
    parser.add_argument("--max-assignments", type=int,
                        help="Development smoke test only; omit for all assignments")
    parser.add_argument("--grid-metrics", type=Path, default=DEFAULT_GRID_METRICS,
                        help="Grid-metric table updated with per-cell final-layer correlations")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Recompute pair distances and summaries from stored embeddings")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        assignments = pd.read_csv(args.output_dir / "matched_path_history_mean_embeddings.csv")
        stability = pd.read_csv(args.output_dir / "matched_path_legal_history_stability.csv")
        previous = json.loads((args.output_dir / "summary.json").read_text(encoding="utf-8"))
        payload = write_summaries(
            args.output_dir, assignments, load_embeddings(assignments), stability,
            args.grid_metrics, previous["checkpoint"],
            int(previous["n_histories_per_assignment"]), int(previous["n_prediction_rows"]),
        )
        print(json.dumps(payload["summary"], indent=2))
        print(json.dumps(payload["final_layer_cell_summary"], indent=2))
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    config = json.loads((args.run_dir / "metrics.json").read_text(encoding="utf-8"))
    model = build_model(config, device)
    model.load_state_dict(
        torch.load(args.run_dir / "best_model.pth", map_location=device, weights_only=True),
        strict=True,
    )
    model.eval()

    reference_blocks = blocks_for(0.5, 1.0)
    histories = legal_growth_orders(reference_blocks)
    if len(histories) != 132:
        raise AssertionError(f"Expected 132 legal histories, got {len(histories)}")
    history_rows = [
        {"history_id": index, "node_order": json.dumps(order, separators=(",", ":"))}
        for index, order in enumerate(histories)
    ]
    write_csv(args.output_dir / "legal_growth_orders.csv", history_rows)

    condition_grid = [
        (float(f_a), float(rho))
        for f_a in np.round(np.linspace(0.1, 0.9, 9), 2)
        for rho in (0.5, 1.0, 2.0, 5.0, 10.0)
    ]
    if args.max_conditions is not None:
        condition_grid = condition_grid[: args.max_conditions]

    assignment_rows: list[dict] = []
    stability_rows: list[dict] = []
    prediction_rows: list[dict] = []
    all_means: list[list[np.ndarray]] = []
    for group, (f_a, rho) in enumerate(condition_grid):
        assignments = unique_assignments(f_a, rho)
        if args.max_assignments is not None:
            assignments = assignments[: args.max_assignments]
        for assignment_index, assignment in enumerate(assignments):
            graphs = [
                make_five_block_graph(f_a, rho, assignment, order)
                for order in histories
            ]
            layers = infer_layers(model, graphs, device, args.batch_size)
            with torch.no_grad():
                predictions = (
                    model.decoder(torch.as_tensor(layers[5], device=device))
                    .detach().cpu().numpy().reshape(-1)
                )
            layer_means = [values.mean(axis=0) for values in layers]
            concept = path_concepts(f_a, rho, assignment)
            all_means.append(layer_means)
            relative = np.abs(np.power(10.0, predictions - predictions.mean()) - 1.0) * 100.0
            stability_rows.append({
                "group": group,
                "f_A": f_a,
                "rho": rho,
                "assignment": assignment_index,
                "n_legal_histories": len(histories),
                "prediction_mean_log10": float(predictions.mean()),
                "prediction_sd_log10": float(predictions.std()),
                "prediction_range_log10": float(predictions.max() - predictions.min()),
                "mean_abs_relative_to_history_mean_percent": float(relative.mean()),
                "max_abs_relative_to_history_mean_percent": float(relative.max()),
            })
            assignment_rows.append({
                "group": group,
                "f_A": f_a,
                "rho": rho,
                "assignment": assignment_index,
                "assignment_species_and_lengths": json.dumps(assignment, separators=(",", ":")),
                "n_legal_histories": len(histories),
                "S_AA_separated": float(concept[0]),
                "S_BB_separated": float(concept[1]),
                "S_AB_separated": float(concept[2]),
                "q_star": float(concept[3]),
                **{
                    f"embedding_L{layer}": json.dumps(layer_means[layer].tolist(), separators=(",", ":"))
                    for layer in range(6)
                },
            })
            for history_id, prediction in enumerate(predictions):
                prediction_rows.append({
                    "group": group,
                    "f_A": f_a,
                    "rho": rho,
                    "assignment": assignment_index,
                    "history_id": history_id,
                    "prediction_log10_chiN": float(prediction),
                    "prediction_chiN": float(10.0 ** prediction),
                })
        print(f"completed {group + 1}/{len(condition_grid)}", flush=True)

    assignments_frame = pd.DataFrame(assignment_rows)
    stability_frame = pd.DataFrame(stability_rows)
    predictions_frame = pd.DataFrame(prediction_rows)
    assignments_frame.to_csv(args.output_dir / "matched_path_history_mean_embeddings.csv", index=False)
    stability_frame.to_csv(args.output_dir / "matched_path_legal_history_stability.csv", index=False)
    predictions_frame.to_csv(args.output_dir / "per_history_predictions.csv", index=False)
    embeddings = [
        np.stack([layer_means[layer] for layer_means in all_means]) for layer in range(N_LAYERS)
    ]
    write_summaries(
        args.output_dir, assignments_frame, embeddings, stability_frame, args.grid_metrics,
        str(args.run_dir.resolve()), len(histories), len(predictions_frame),
    )


if __name__ == "__main__":
    main()
