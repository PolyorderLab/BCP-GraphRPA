#!/usr/bin/env python3
"""Summarize 6- to 10-block extrapolation metrics, distributions, and stratifications.

Exports the 2,500-architecture OOD response manifest, distribution and topology-shape
summaries, cross-model five-seed extrapolation tables, and branch-count and
junction-degree stratifications.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
SEEDS = (202601, 202602, 202603, 202604, 202605)
MODELS = ("GNN", "MLP", "Transformer")
METRICS = ("MAPE", "RMSE", "MAE", "R2")
REPRESENTATIVE_OOD = (
    "6blocks_sample_00089",
    "7blocks_sample_00366",
    "8blocks_sample_00146",
    "9blocks_sample_00057",
    "10blocks_sample_00235",
)


def classify_shape(n_branch: int) -> str:
    """Assign a tree-topology shape class from the count of degree >= 3 junctions."""
    if n_branch == 0:
        return "linear_path"
    if n_branch == 1:
        return "single_junction_star"
    if n_branch == 2:
        return "two_junction_branched_tree"
    return "multi_junction_branched_tree"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute original-scale MAPE, RMSE, MAE, R2, and MaxAE."""
    residual = y_pred - y_true
    ape = np.abs(residual) / np.clip(np.abs(y_true), 1e-12, None) * 100.0
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MAPE": float(ape.mean()),
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "MAE": float(np.mean(np.abs(residual))),
        "R2": float(1.0 - np.sum(residual**2) / ss_tot) if ss_tot > 0.0 else float("nan"),
        "MaxAE": float(np.max(np.abs(residual))),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a non-empty list of dictionaries to UTF-8 CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    """Compute min, quantiles, mean, max, and sample SD for a numeric array."""
    q05, q25, q50, q75, q95 = np.quantile(values, [0.05, 0.25, 0.50, 0.75, 0.95])
    return {
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_q05": float(q05),
        f"{prefix}_q25": float(q25),
        f"{prefix}_median": float(q50),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_q75": float(q75),
        f"{prefix}_q95": float(q95),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_std": float(np.std(values, ddof=1)),
    }


def load_prediction_stores(data_dir: Path) -> dict[str, dict[int, pd.DataFrame]]:
    """Load sorted 2,500-row prediction tables for all models and seeds."""
    stores: dict[str, dict[int, pd.DataFrame]] = {m: {} for m in MODELS}
    for seed in SEEDS:
        df_g = pd.read_csv(data_dir / f"gnn/seed{seed}/transfer_predictions.csv")
        stores["GNN"][seed] = df_g.sort_values("sample_name").reset_index(drop=True)

        with np.load(data_dir / f"mlp/seed{seed}_ood_predictions.npz", allow_pickle=True) as npz:
            df_m = pd.DataFrame(
                {
                    "sample_name": [str(x).replace(".yml", "") for x in npz["sample_id"]],
                    "block_count": npz["block_count"].astype(int),
                    "y_true": npz["y_true"].astype(float),
                    "y_pred": npz["y_pred"].astype(float).reshape(-1),
                }
            )
        stores["MLP"][seed] = df_m.sort_values("sample_name").reset_index(drop=True)

        df_t = pd.read_csv(data_dir / f"transformer/seed{seed}_transfer_6to10blocks_predictions.csv")
        df_t["sample_name"] = df_t["sample_name"].astype(str).str.replace(".yml", "", regex=False)
        stores["Transformer"][seed] = df_t.sort_values("sample_name").reset_index(drop=True)
    return stores


def main() -> None:
    """Build manifests, distribution summaries, and stratified OOD tables."""
    ood_dir = ROOT / "data/datasets/6to10blocks_500_each"
    extrap_dir = ROOT / "results/source_data/block_extrapolation"
    hb_dir = extrap_dir / "high_branching"
    deg4_dir = extrap_dir / "degree4_6to10"

    old_branch = hb_dir / "official_6to10_branch_count_stratification.csv"
    deg4_branch = deg4_dir / "deg4_branch_count_stratification.csv"
    if old_branch.is_file() and not deg4_branch.is_file():
        deg4_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old_branch, deg4_branch)

    stores = load_prediction_stores(extrap_dir)

    # Compute five-seed mean GNN predictions per sample for the OOD manifest.
    sample_names = stores["GNN"][SEEDS[0]]["sample_name"].tolist()
    gnn_mean_pred = np.mean([stores["GNN"][s]["y_pred"].to_numpy(float) for s in SEEDS], axis=0)
    gnn_pred_map = dict(zip(sample_names, gnn_mean_pred.tolist(), strict=True))

    yml_paths = sorted(ood_dir.glob("[6-9]blocks_sample_*.yml")) + sorted(ood_dir.glob("10blocks_sample_*.yml"))
    yml_paths = sorted(yml_paths, key=lambda p: p.stem)
    if len(yml_paths) != 2500:
        raise RuntimeError(f"Expected 2,500 OOD YAML files, found {len(yml_paths)}")

    manifest_rows = []
    for path in yml_paths:
        with path.open(encoding="utf-8") as handle:
            system = yaml.safe_load(handle)["system"]
        blocks = system["components"][0]["blocks"]
        deg_counter = Counter(str(end) for blk in blocks for end in blk["ends"])
        deg_seq = sorted(deg_counter.values(), reverse=True)
        n_branch = sum(1 for d in deg_seq if d >= 3)
        fracs = [float(blk["length"]) for blk in blocks]
        f_a = sum(float(blk["length"]) for blk in blocks if "A" in str(blk["segment"]))
        n_a = sum(1 for blk in blocks if "A" in str(blk["segment"]))
        chi_n = float(system["χN_star"])
        k_star = float(system["k_star"])
        y_pred = float(gnn_pred_map[path.stem])
        abs_err = abs(y_pred - chi_n)
        manifest_rows.append(
            {
                "sample_name": path.stem,
                "block_count": len(blocks),
                "dataset_topology": str(system["topology"]),
                "chiN_star": chi_n,
                "k_star": k_star,
                "log10_chiN_star": math.log10(chi_n),
                "f_A": f_a,
                "f_B": 1.0 - f_a,
                "n_A_blocks": n_a,
                "n_B_blocks": len(blocks) - n_a,
                "min_block_fraction": float(min(fracs)),
                "max_block_fraction": float(max(fracs)),
                "n_nodes": len(deg_seq),
                "n_edges": len(blocks),
                "is_tree": len(deg_seq) == len(blocks) + 1,
                "max_degree": int(max(deg_seq)),
                "n_branch_nodes": int(n_branch),
                "degree_sequence": " ".join(map(str, deg_seq)),
                "shape_class": classify_shape(n_branch),
                "y_true": chi_n,
                "y_pred": y_pred,
                "abs_error": abs_err,
                "ape_percent": abs_err / max(abs(chi_n), 1e-12) * 100.0,
            }
        )

    manifest_path = ROOT / "data/architecture_distributions/responses/ood_6to10blocks_response_manifest.csv"
    write_csv(manifest_path, manifest_rows)
    manifest = pd.DataFrame(manifest_rows)

    # Export distribution and shape summary CSVs plus representative OOD YAMLs.
    dist_src_dir = ROOT / "results/source_data/architecture_distributions"
    ood_src_yml_dir = dist_src_dir / "ood"
    if ood_src_yml_dir.is_dir():
        for old_yml in ood_src_yml_dir.glob("*.yml"):
            old_yml.unlink()
    ood_src_yml_dir.mkdir(parents=True, exist_ok=True)
    for stem in REPRESENTATIVE_OOD:
        shutil.copy2(ood_dir / f"{stem}.yml", ood_src_yml_dir / f"{stem}.yml")

    dist_rows = []
    for scope in ["all", 6, 7, 8, 9, 10]:
        sub = manifest if scope == "all" else manifest[manifest["block_count"] == scope]
        row: dict[str, object] = {"block_count": scope, "n": len(sub)}
        for col in ("chiN_star", "log10_chiN_star", "k_star", "f_A", "min_block_fraction", "ape_percent", "abs_error"):
            row.update(summary_stats(sub[col].to_numpy(float), col))
        dist_rows.append(row)
    write_csv(dist_src_dir / "transfer_test_distribution_summary.csv", dist_rows)

    shape_rows = []
    for blk in range(6, 11):
        sub = manifest[manifest["block_count"] == blk]
        for shape_cls, grp in sub.groupby("shape_class", sort=True):
            shape_rows.append(
                {
                    "block_count": blk,
                    "shape_class": shape_cls,
                    "count": len(grp),
                    "fraction_within_block_count": len(grp) / len(sub),
                }
            )
    write_csv(dist_src_dir / "transfer_test_shape_distribution.csv", shape_rows)

    # Export unified five-seed summary CSVs across GNN, MLP, and Transformer.
    overall_rows, block_rows = [], []
    for model in MODELS:
        for seed in SEEDS:
            frame = stores[model][seed]
            m_all = compute_metrics(frame["y_true"].to_numpy(float), frame["y_pred"].to_numpy(float))
            overall_rows.append({"model": model, "seed": seed, **{k: m_all[k] for k in METRICS}})
            for blk, grp in frame.groupby("block_count", sort=True):
                m_blk = compute_metrics(grp["y_true"].to_numpy(float), grp["y_pred"].to_numpy(float))
                block_rows.append({"model": model, "seed": seed, "block_count": int(blk), **{k: m_blk[k] for k in METRICS}})

    overall_df = pd.DataFrame(overall_rows)
    per_block_df = pd.DataFrame(block_rows)
    overall_df.to_csv(extrap_dir / "all_models_per_seed_metrics.csv", index=False)
    per_block_df.to_csv(extrap_dir / "all_models_per_seed_per_block_metrics.csv", index=False)
    overall_df.groupby("model")[list(METRICS)].agg(["mean", "std"]).reindex(MODELS).to_csv(extrap_dir / "all_models_summary.csv")
    per_block_df.groupby(["model", "block_count"])[list(METRICS)].agg(["mean", "std"]).to_csv(extrap_dir / "all_models_per_block_summary.csv")

    # Map per-seed predictions for stratification tables.
    pred_lookup = {
        m: {s: dict(zip(stores[m][s]["sample_name"], stores[m][s]["y_pred"].to_numpy(float), strict=True)) for s in SEEDS}
        for m in MODELS
    }

    # 1. Branch-junction count stratification on the unconstrained 6-10 block set.
    branch_rows = []
    slices: list[tuple[str, pd.DataFrame]] = []
    for nb in sorted(manifest["n_branch_nodes"].unique()):
        slices.append(("all_6to10", manifest[manifest["n_branch_nodes"] == nb]))
    for blk in range(6, 11):
        for nb in sorted(manifest[manifest["block_count"] == blk]["n_branch_nodes"].unique()):
            sub = manifest[(manifest["block_count"] == blk) & (manifest["n_branch_nodes"] == nb)]
            if len(sub) >= 5:
                slices.append((str(blk), sub))

    for scope, sub in slices:
        yt = sub["chiN_star"].to_numpy(float)
        row = {
            "block_count_scope": scope,
            "n_branch_nodes": int(sub["n_branch_nodes"].iloc[0]),
            "num_samples": len(sub),
            "mean_block_count": float(sub["block_count"].mean()),
            "mean_max_degree": float(sub["max_degree"].mean()),
        }
        for model in MODELS:
            seed_ms = [compute_metrics(yt, np.asarray([pred_lookup[model][s][nm] for nm in sub["sample_name"]], dtype=float)) for s in SEEDS]
            row[f"{model}_MAPE_mean"] = float(np.mean([x["MAPE"] for x in seed_ms]))
            row[f"{model}_MAPE_sd"] = float(np.std([x["MAPE"] for x in seed_ms], ddof=1))
            row[f"{model}_R2_mean"] = float(np.mean([x["R2"] for x in seed_ms]))
            row[f"{model}_R2_sd"] = float(np.std([x["R2"] for x in seed_ms], ddof=1))
        branch_rows.append(row)
    write_csv(hb_dir / "official_6to10_branch_count_stratification.csv", branch_rows)

    # 2. Maximum-junction-degree stratification (d_max <= 4 vs. d_max >= 5) on the unconstrained 6-10 block set.
    deg_rows = []
    deg_slices: list[tuple[str, str, pd.DataFrame]] = [
        ("all_6to10", "d_max<=4", manifest[manifest["max_degree"] <= 4]),
        ("all_6to10", "d_max>=5", manifest[manifest["max_degree"] >= 5]),
    ]
    for blk in range(6, 11):
        sub_b = manifest[manifest["block_count"] == blk]
        deg_slices.append((str(blk), "d_max<=4", sub_b[sub_b["max_degree"] <= 4]))
        deg_slices.append((str(blk), "d_max>=5", sub_b[sub_b["max_degree"] >= 5]))

    for scope, regime, sub in deg_slices:
        if len(sub) == 0:
            continue
        yt = sub["chiN_star"].to_numpy(float)
        total_in_scope = len(manifest) if scope == "all_6to10" else 500
        row = {
            "block_count_scope": scope,
            "degree_regime": regime,
            "num_samples": len(sub),
            "fraction_percent": len(sub) / total_in_scope * 100.0,
            "max_observed_degree": int(sub["max_degree"].max()),
        }
        for model in MODELS:
            seed_ms = [compute_metrics(yt, np.asarray([pred_lookup[model][s][nm] for nm in sub["sample_name"]], dtype=float)) for s in SEEDS]
            row[f"{model}_MAPE_mean"] = float(np.mean([x["MAPE"] for x in seed_ms]))
            row[f"{model}_MAPE_sd"] = float(np.std([x["MAPE"] for x in seed_ms], ddof=1))
            row[f"{model}_R2_mean"] = float(np.mean([x["R2"] for x in seed_ms]))
            row[f"{model}_R2_sd"] = float(np.std([x["R2"] for x in seed_ms], ddof=1))
        deg_rows.append(row)
    write_csv(hb_dir / "official_6to10_degree_stratification.csv", deg_rows)

    print("=== Distribution medians (log10 chiN*) ===")
    for r in dist_rows:
        print(f"  {r['block_count']}: median={r['log10_chiN_star_median']:.4f}, q25={r['log10_chiN_star_q25']:.4f}, q75={r['log10_chiN_star_q75']:.4f}")
    print("\n=== Overall 5-seed summary ===")
    print(overall_df.groupby("model")[list(METRICS)].agg(["mean", "std"]).reindex(MODELS).to_string())
    print("\n=== Per-block 5-seed summary ===")
    print(per_block_df.groupby(["model", "block_count"])[list(METRICS)].agg(["mean", "std"]).to_string())
    print("\n=== Degree stratification ===")
    print(pd.DataFrame(deg_rows).to_string(index=False))


if __name__ == "__main__":
    main()
