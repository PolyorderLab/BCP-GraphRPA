#!/usr/bin/env python3
"""Evaluate controlled depth checkpoints on matched path counterfactuals."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.ira_graph_common import GINEEncoder, SingleTaskRegressor  # noqa: E402

DEFAULT_DATA_DIR = ROOT / "data/interpretability"
DEFAULT_RESULTS_DIR = ROOT / "results/source_data/interpretability/results"
DEFAULT_CHECKPOINT_ROOT = ROOT / "results/source_data/interpretability/depth_ablation_controlled_bs512"


def build(depth: int, device: torch.device) -> SingleTaskRegressor:
    return SingleTaskRegressor(GINEEncoder(3, 2, 256, depth), 256, 1).to(device)


def make_graph(blocks: list[dict]) -> Data:
    nodes: list[str] = []
    for block in blocks:
        for node in (block["u"], block["v"]):
            if node not in nodes:
                nodes.append(node)
    node_id = {node: idx for idx, node in enumerate(nodes)}
    degrees = np.zeros(32, dtype=np.float32)
    for block in blocks:
        degrees[node_id[block["u"]]] += 1
        degrees[node_id[block["v"]]] += 1
    x = np.stack([degrees == 1, degrees > 1, degrees], axis=1).astype(np.float32)
    edges, attrs = [], []
    for block in blocks:
        u, v = node_id[block["u"]], node_id[block["v"]]
        attr = (block["f"], float(block["species"] == "A"))
        edges.extend([(u, v), (v, u)])
        attrs.extend([attr, attr])
    physical_directed = len(edges)
    for node in range(32):
        edges.extend([(32, node), (node, 32)])
        attrs.extend([(0.0, 0.0), (0.0, 0.0)])
    data = Data(
        x=torch.tensor(np.vstack([x, np.zeros((1, 3), np.float32)])),
        edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(attrs, dtype=torch.float32),
        batch=torch.zeros(33, dtype=torch.long),
    )
    data.physical_directed = physical_directed
    return data


def predict(model: SingleTaskRegressor, data: Data, device: torch.device) -> float:
    data = data.to(device)
    with torch.no_grad():
        return float(torch.pow(torch.tensor(10.0, device=device), model(data).reshape(())).cpu())


def layer_embeddings(model: SingleTaskRegressor, data: Data, device: torch.device) -> list[np.ndarray]:
    data = data.to(device)
    encoder = model.encoder
    x = data.x
    pooled = [global_mean_pool(x, data.batch).detach().cpu().numpy().reshape(-1)]
    with torch.no_grad():
        for idx, conv in enumerate(encoder.convs):
            x = conv(x, data.edge_index, edge_attr=encoder.edge_lin[idx](data.edge_attr))
            if idx != encoder.num_layers - 1:
                x = encoder.relu(x)
            pooled.append(global_mean_pool(x, data.batch).cpu().numpy().reshape(-1))
    return pooled


def blocks_from_row(row) -> list[dict]:
    words = row.topology.split(".")
    blocks, index = [], 0
    for arm, word in enumerate(words):
        previous = "c"
        for pos, species in enumerate(word):
            nxt = f"a{arm}_{pos}"
            index += 1
            blocks.append({
                "label": f"e{index}",
                "species": species,
                "u": previous,
                "v": nxt,
                "f": row.f_A / 3 if species == "A" else (1 - row.f_A) / 2,
            })
            previous = nxt
    return blocks


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.base_dir is not None:
        family_csv = args.family_csv or (args.base_dir / "results/path_distance_matched_family.csv")
        checkpoint_root = args.checkpoint_root or (args.base_dir / "depth_ablation_controlled_bs512")
        output_dir = args.output_dir or (args.base_dir / "results")
        return family_csv, checkpoint_root, output_dir
    family_csv = args.family_csv
    if family_csv is None:
        candidate = DEFAULT_DATA_DIR / "path_distance_matched_family.csv"
        family_csv = candidate if candidate.is_file() else (DEFAULT_RESULTS_DIR / "path_distance_matched_family.csv")
    checkpoint_root = args.checkpoint_root or DEFAULT_CHECKPOINT_ROOT
    output_dir = args.output_dir or DEFAULT_RESULTS_DIR
    return family_csv, checkpoint_root, output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--family-csv", type=Path, default=None)
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    family_csv, checkpoint_root, output_dir = resolve_paths(args)
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    family = pd.read_csv(family_csv)
    concepts = [
        "S_AA",
        "S_BB",
        "S_AB",
        "S_AA_separated",
        "S_BB_separated",
        "S_AB_separated",
        "q_star",
    ]
    concept_z = StandardScaler().fit_transform(family[concepts])
    all_predictions, summaries = [], []
    for depth in range(1, 6):
        checkpoint = checkpoint_root / f"depth_{depth}_seed202601/best_model.pth"
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        model = build(depth, device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        model.eval()
        predictions, embeddings = [], []
        for row in family.itertuples(index=False):
            data = make_graph(blocks_from_row(row))
            predictions.append(predict(model, data, device))
            embeddings.append(layer_embeddings(model, data, device)[-1])
        embeddings = StandardScaler().fit_transform(np.stack(embeddings))
        temp = family[["family", "topology", "f_A", "chiN_RPA"]].copy()
        temp["depth"] = depth
        temp["chiN_GNN"] = predictions
        all_predictions.append(temp)
        for family_name in ["all"] + sorted(temp.family.unique()):
            subset = temp if family_name == "all" else temp[temp.family == family_name]
            rpa_dist, embedding_dist, delta_rpa, delta_gnn = [], [], [], []
            for (_, _), indices in subset.groupby(["family", "f_A"]).groups.items():
                indices = np.asarray(list(indices))
                if len(indices) < 2:
                    continue
                rpa_dist.extend(pdist(concept_z[indices]))
                embedding_dist.extend(pdist(embeddings[indices]))
                delta_rpa.extend(pdist(temp.loc[indices, ["chiN_RPA"]]))
                delta_gnn.extend(pdist(temp.loc[indices, ["chiN_GNN"]]))
            truth, pred = subset.chiN_RPA.to_numpy(), subset.chiN_GNN.to_numpy()
            summaries.append({
                "depth": depth,
                "path_family": family_name,
                "n_samples": len(subset),
                "n_counterfactual_pairs": len(delta_rpa),
                "R2": r2_score(truth, pred),
                "MAPE_percent": np.mean(np.abs(pred - truth) / truth) * 100,
                "rho_delta_GNN_vs_delta_RPA": spearmanr(delta_gnn, delta_rpa).statistic,
                "rho_embedding_vs_RPA_path_concepts": spearmanr(embedding_dist, rpa_dist).statistic,
            })
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    summaries_df = pd.DataFrame(summaries)
    predictions_df.to_csv(output_dir / "depth_ablation_predictions.csv", index=False)
    summaries_df.to_csv(output_dir / "depth_ablation_summary.csv", index=False)
    print(summaries_df.to_string(index=False))


if __name__ == "__main__":
    main()
