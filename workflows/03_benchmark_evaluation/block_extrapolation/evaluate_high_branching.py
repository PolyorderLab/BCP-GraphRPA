#!/usr/bin/env python3
"""Evaluate frozen GNN, MLP, and Transformer models on higher-functionality topologies.

Computes five-seed out-of-distribution predictions across 5-arm stars (m=5, d=5),
6-block 5-branch chains (m=6, d=5), and 6-arm stars (m=6, d=6), alongside
branch-junction stratification on the 6- to 10-block set and causal token/position
interventions on the canonical Transformer.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader as GeoDataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "workflows/02_model_selection/supplementary_confirmation"))
sys.path.insert(0, str(ROOT / "workflows/02_model_selection/mlp"))
sys.path.insert(0, str(ROOT / "workflows/02_model_selection/transformer/dependencies_handoff/models"))

import train_single_chin_supplementary_confirmation as gnn_source  # noqa: E402
from analyze_descriptors import _record_from_yml  # noqa: E402
from baseline_common import load_yml_records, predict  # noqa: E402
from polymer_descriptors import DESCRIPTOR_NAMES  # noqa: E402
from src.data_utils import load_and_process_dataset  # noqa: E402
from src.models.gnn_validation_worker import evaluate as evaluate_gnn_loader  # noqa: E402
from src.models.mlp_validation_worker import MLP  # noqa: E402
from train_transformer_polymer_type import (  # noqa: E402
    PolymerTypeDataset,
    PolymerTypeTransformerRegressor,
    UNK_TOKEN,
    forward_batch,
    polymer_type_collate,
)

SEEDS = (202601, 202602, 202603, 202604, 202605)
GROUPS = ("5arm_star", "6block_5branch", "6arm_star")
MLP_FEATURES = ["SLE", "r_deg", "CV_arm", "n_leaves", "M_AB", "IR", "D_f", "ISC", "CAF", "tau_mean", "f_A"]
TRAINED_MAX_SEQ_LEN = 64

torch.set_num_threads(4)
if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
    torch.backends.mha.set_fastpath_enabled(False)

DEFAULT_DATA_DIR = ROOT / "data/datasets/high_branching_500_each"
DEFAULT_ID_DIR = ROOT / "data/datasets/n_test_2k_leakage_free_seed43_independent"
DEFAULT_OUT_DIR = ROOT / "results/source_data/block_extrapolation/high_branching"


def parse_args() -> argparse.Namespace:
    """Parse command-line paths and execution parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--id-dir", type=Path, default=DEFAULT_ID_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def sample_group(sample_name: str) -> str:
    """Extract the topology group prefix from a sample stem."""
    match = re.match(r"(5arm_star|6block_5branch|6arm_star)_sample_\d+$", sample_name)
    if not match:
        raise ValueError(f"Unrecognized high-branching sample name: {sample_name!r}")
    return match.group(1)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAPE, RMSE, MAE, R2, and MaxAE on the original target scale."""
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
    if not rows:
        raise ValueError(f"Cannot write empty row list to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def alias_oov_token(token: str, vocab: dict[str, int]) -> str:
    """Map out-of-vocabulary structural and chain-label tokens to nearest trained tokens."""
    if token in vocab:
        return token
    if re.fullmatch(r"B\d+", token):
        return "B5"
    if re.fullmatch(r"E\d+", token):
        return "E4"
    if re.fullmatch(r"J\d+", token):
        return "J4"
    if set(token) <= {"A", "B"} and len(token) >= 6:
        prefix = token[:5]
        return prefix if prefix in vocab else "AABBA"
    return token


class TokenInterventionDataset(Dataset):
    """Apply inference-time token aliasing or masking to a canonical PolymerTypeDataset."""

    def __init__(self, base: PolymerTypeDataset, vocab: dict[str, int], mode: str):
        self.base = base
        self.vocab = vocab
        self.mode = mode
        self.unk_id = vocab[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        item = self.base[idx]
        tokens = self.base.sequences[idx][0]
        if self.mode == "baseline":
            ids = torch.tensor([self.vocab.get(tok, self.unk_id) for tok in tokens], dtype=torch.long)
        elif self.mode == "alias_chain_label":
            ids = torch.tensor(
                [self.vocab.get(alias_oov_token(tok, self.vocab) if i == 3 else tok, self.unk_id) for i, tok in enumerate(tokens)],
                dtype=torch.long,
            )
        elif self.mode == "alias_all_oov":
            ids = torch.tensor([self.vocab.get(alias_oov_token(tok, self.vocab), self.unk_id) for tok in tokens], dtype=torch.long)
        elif self.mode == "mask_chain_label":
            ids = torch.tensor([self.unk_id if i == 3 else self.vocab.get(tok, self.unk_id) for i, tok in enumerate(tokens)], dtype=torch.long)
        elif self.mode == "mask_block_ids":
            ids = torch.tensor(
                [self.unk_id if re.fullmatch(r"B\d+", tok) else self.vocab.get(tok, self.unk_id) for tok in tokens],
                dtype=torch.long,
            )
        elif self.mode == "mask_endpoint_ids":
            ids = torch.tensor(
                [self.unk_id if re.fullmatch(r"[EJ]\d+", tok) else self.vocab.get(tok, self.unk_id) for tok in tokens],
                dtype=torch.long,
            )
        else:
            raise ValueError(f"Unsupported intervention mode: {self.mode}")
        return {**item, "ids": ids}


def load_high_branching_records(test_dir: Path) -> list[dict]:
    """Load and validate the 1,500 higher-functionality YAML records."""
    records = []
    for path in sorted(test_dir.glob("*_sample_*.yml")):
        with path.open(encoding="utf-8") as handle:
            system = yaml.safe_load(handle)["system"]
        target = float(system["χN_star"])
        records.append(
            {
                "base_name": path.stem,
                "path": path,
                "group": sample_group(path.stem),
                "system": system,
                "target_log": float(np.log10(max(target, 1e-6))),
                "target_raw": target,
            }
        )
    counts = {g: sum(1 for r in records if r["group"] == g) for g in GROUPS}
    if len(records) != 1500 or any(counts[g] != 500 for g in GROUPS):
        raise RuntimeError(f"Expected 500 records per group in {test_dir}, observed {counts}")
    return records


def export_release_manifests(test_dir: Path, records: list[dict], gnn_mean_preds: dict[str, float]) -> None:
    """Export generation summary and per-sample response manifest matching repository conventions."""
    summary_src = test_dir / "generation_summary.yml"
    summary_dst = ROOT / "data/splits/release_manifests/ood_high_branching_generation_summary.yml"
    if summary_src.exists():
        summary_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(summary_src, summary_dst)

    manifest_rows = []
    for rec in records:
        blocks = rec["system"]["components"][0]["blocks"]
        deg_map: dict[str, int] = {}
        f_a = 0.0
        n_a = 0
        fracs = []
        for blk in blocks:
            fl = float(blk["length"])
            fracs.append(fl)
            if str(blk["segment"]) == "A":
                f_a += fl
                n_a += 1
            for end in blk["ends"]:
                deg_map[str(end)] = deg_map.get(str(end), 0) + 1
        deg_seq = sorted(deg_map.values(), reverse=True)
        y_true = float(rec["target_raw"])
        y_pred = float(gnn_mean_preds[rec["base_name"]])
        abs_err = abs(y_pred - y_true)
        manifest_rows.append(
            {
                "sample_name": rec["base_name"],
                "topology_group": rec["group"],
                "block_count": len(blocks),
                "dataset_topology": str(rec["system"]["topology"]),
                "chiN_star": y_true,
                "k_star": float(rec["system"]["k_star"]),
                "log10_chiN_star": float(rec["target_log"]),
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
                "n_branch_nodes": int(sum(1 for d in deg_seq if d >= 3)),
                "degree_sequence": " ".join(map(str, deg_seq)),
                "y_true": y_true,
                "y_pred_gnn_mean": y_pred,
                "abs_error_gnn_mean": abs_err,
                "ape_percent_gnn_mean": abs_err / max(abs(y_true), 1e-12) * 100.0,
            }
        )
    write_csv(
        ROOT / "data/architecture_distributions/responses/ood_high_branching_response_manifest.csv",
        manifest_rows,
    )


def evaluate_gnn_models(test_dir: Path, out_dir: Path, batch_size: int) -> tuple[list[dict], list[dict], dict[str, float]]:
    """Run five-seed frozen GNN inference on the higher-functionality benchmark."""
    data = load_and_process_dataset(str(test_dir), task_type="chiN")
    names = [p.stem for p in sorted(test_dir.glob("*_sample_*.mat"))]
    groups = np.asarray([sample_group(nm) for nm in names])
    blocks = np.asarray([int(item.num_blocks.reshape(-1)[0].item()) for item in data], dtype=np.int64)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    per_seed_overall = []
    per_seed_group = []
    pred_accum = np.zeros(len(names), dtype=np.float64)

    for seed in SEEDS:
        ckpt_dir = ROOT / f"checkpoints/gnn/seed{seed}"
        config = json.loads((ckpt_dir / "metrics.json").read_text(encoding="utf-8"))
        wrapped = gnn_source.build_wrapped_dataset(data, config)
        loader = GeoDataLoader(wrapped, batch_size=batch_size, shuffle=False)
        model = gnn_source.build_model(config, wrapped, device)
        model.load_state_dict(torch.load(ckpt_dir / "best_model.pth", map_location=device, weights_only=True))
        pred_log, true_log, _ = evaluate_gnn_loader(model, loader, device)
        y_pred = 10.0 ** np.asarray(pred_log)
        y_true = 10.0 ** np.asarray(true_log)
        pred_accum += y_pred

        seed_dir = out_dir / "gnn" / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        abs_err = np.abs(y_pred - y_true)
        ape = abs_err / np.clip(np.abs(y_true), 1e-12, None) * 100.0
        np.savez_compressed(
            seed_dir / "transfer_predictions.npz",
            sample_name=np.asarray(names),
            topology_group=groups,
            block_count=blocks,
            y_true=y_true,
            y_pred=y_pred,
            y_true_log=true_log,
            y_pred_log=pred_log,
            abs_error=abs_err,
            ape_percent=ape,
        )
        write_csv(
            seed_dir / "transfer_predictions.csv",
            [
                {
                    "sample_name": nm,
                    "topology_group": grp,
                    "block_count": int(blk),
                    "y_true": float(yt),
                    "y_pred": float(yp),
                    "abs_error": float(ae),
                    "ape_percent": float(ap),
                }
                for nm, grp, blk, yt, yp, ae, ap in zip(names, groups, blocks, y_true, y_pred, abs_err, ape, strict=True)
            ],
        )

        grp_rows = []
        for grp in GROUPS:
            mask = groups == grp
            m_vals = compute_regression_metrics(y_true[mask], y_pred[mask])
            row = {"model": "GNN", "seed": seed, "topology_group": grp, "num_samples": int(mask.sum()), **m_vals}
            grp_rows.append(row)
            per_seed_group.append(row)
        write_csv(seed_dir / "per_group_metrics.csv", grp_rows)

        overall = compute_regression_metrics(y_true, y_pred)
        per_seed_overall.append({"model": "GNN", "seed": seed, "num_samples": len(y_true), **overall})
        (seed_dir / "transfer_metrics.json").write_text(
            json.dumps({"seed": seed, "num_samples": len(y_true), **overall, "per_group_metrics": grp_rows}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[GNN] seed {seed}: overall MAPE={overall['MAPE']:.4f}%", flush=True)

    mean_preds = dict(zip(names, (pred_accum / len(SEEDS)).tolist(), strict=True))
    return per_seed_overall, per_seed_group, mean_preds


def evaluate_mlp_models(records: list[dict], out_dir: Path) -> tuple[list[dict], list[dict]]:
    """Run five-seed frozen descriptor-MLP inference on the higher-functionality benchmark."""
    rows = [_record_from_yml(str(rec["path"])) for rec in records]
    frame = pd.DataFrame(rows, columns=["sample_id", *DESCRIPTOR_NAMES, "chiN_star", "log10_chiN_star"])
    groups = np.asarray([sample_group(str(nm)) for nm in frame["sample_id"]])
    blocks = np.asarray([len(rec["system"]["components"][0]["blocks"]) for rec in records], dtype=np.int64)
    x_raw = frame[MLP_FEATURES].to_numpy(dtype=np.float32)
    y_true_log = frame["log10_chiN_star"].to_numpy(dtype=np.float32)
    y_true = 10.0 ** y_true_log.astype(np.float64)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    mlp_dir = out_dir / "mlp"
    mlp_dir.mkdir(parents=True, exist_ok=True)
    per_seed_overall = []
    per_seed_group = []

    for seed in SEEDS:
        ckpt = ROOT / f"checkpoints/mlp/seed{seed}/model.pt"
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        x_scaled = (
            (x_raw - np.asarray(payload["scaler_mean"], dtype=np.float32))
            / np.asarray(payload["scaler_scale"], dtype=np.float32)
        ).astype(np.float32)
        model = MLP(len(MLP_FEATURES), payload["hidden_dim"], payload["depth"], payload["dropout"])
        model.load_state_dict(payload["model_state_dict"])
        model.to(device).eval()
        with torch.no_grad():
            y_pred_log = model(torch.from_numpy(x_scaled).to(device)).cpu().numpy().ravel()
        y_pred = 10.0 ** y_pred_log.astype(np.float64)
        abs_err = np.abs(y_pred - y_true)
        ape = abs_err / np.clip(np.abs(y_true), 1e-12, None) * 100.0

        np.savez_compressed(
            mlp_dir / f"seed{seed}_ood_predictions.npz",
            sample_id=frame["sample_id"].to_numpy(),
            topology_group=groups,
            block_count=blocks,
            y_true_log=y_true_log,
            y_pred_log=y_pred_log,
            y_true=y_true,
            y_pred=y_pred,
            abs_error=abs_err,
            ape_percent=ape,
        )
        overall = compute_regression_metrics(y_true, y_pred)
        per_seed_overall.append({"model": "MLP", "seed": seed, "num_samples": len(y_true), **overall})
        for grp in GROUPS:
            mask = groups == grp
            per_seed_group.append(
                {"model": "MLP", "seed": seed, "topology_group": grp, "num_samples": int(mask.sum()), **compute_regression_metrics(y_true[mask], y_pred[mask])}
            )
        print(f"[MLP] seed {seed}: overall MAPE={overall['MAPE']:.4f}%", flush=True)

    write_csv(mlp_dir / "per_seed_overall_metrics.csv", per_seed_overall)
    write_csv(mlp_dir / "per_seed_per_group_metrics.csv", per_seed_group)
    return per_seed_overall, per_seed_group


def build_transformer(config: dict, vocab: dict) -> PolymerTypeTransformerRegressor:
    """Instantiate a PolymerTypeTransformerRegressor from saved run configuration."""
    return PolymerTypeTransformerRegressor(
        vocab_size=len(vocab),
        d_model=int(config["d_model"]),
        num_heads=int(config["num_heads"]),
        num_layers=int(config["num_layers"]),
        dim_feedforward=int(config["d_model"]) * int(config["ff_mult"]),
        dropout=float(config["dropout"]),
        max_len=128,
        readout=config["readout"],
        position_encoding=config["position_encoding"],
        numeric_mode="side_channel",
    )


def evaluate_transformer_models_and_interventions(
    records: list[dict],
    id_dir: Path,
    out_dir: Path,
    batch_size: int,
) -> tuple[list[dict], list[dict]]:
    """Evaluate frozen Transformer checkpoints and run token/position causal interventions."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tfm_dir = out_dir / "transformer"
    tfm_dir.mkdir(parents=True, exist_ok=True)

    first_vocab = json.loads((ROOT / "checkpoints/transformer/seed202601/vocab.json").read_text(encoding="utf-8"))
    base_ood = PolymerTypeDataset(
        records,
        vocab=first_vocab,
        order_variant="canonical",
        seed=202601,
        max_len=128,
        numeric_mode="side_channel",
        representation="full_topology",
        canonicalization="strict",
    )

    id_records = load_yml_records(str(id_dir), task_type="chiN")
    base_id = PolymerTypeDataset(
        id_records,
        vocab=first_vocab,
        order_variant="canonical",
        seed=202601,
        max_len=128,
        numeric_mode="side_channel",
        representation="full_topology",
        canonicalization="strict",
    )

    # Export exact sequence-length and OOV token audit per group.
    audit_rows = []
    for ds_label, ds_obj, grp_fn in [
        ("in_domain_2to5", base_id, lambda r: f"in_domain_{len(r['system']['components'][0]['blocks'])}blocks"),
        ("high_branching", base_ood, lambda r: r["group"]),
    ]:
        grouped_items: dict[str, list[tuple[list[str], str]]] = {}
        for rec, (toks, _) in zip(ds_obj.records, ds_obj.sequences, strict=True):
            key = grp_fn(rec)
            grouped_items.setdefault(key, []).append((toks, rec["base_name"]))
        for key, items in sorted(grouped_items.items()):
            lengths = [len(tks) for tks, _ in items]
            unks = [[t for t in tks if t not in first_vocab] for tks, _ in items]
            unique_oov = sorted({t for u in unks for t in u})
            audit_rows.append(
                {
                    "dataset": ds_label,
                    "group": key,
                    "num_samples": len(items),
                    "mean_sequence_length": float(np.mean(lengths)),
                    "untrained_position_count": float(np.mean([max(0, ln - TRAINED_MAX_SEQ_LEN) for ln in lengths])),
                    "mean_unk_token_count": float(np.mean([len(u) for u in unks])),
                    "mean_unk_token_rate_percent": float(np.mean([len(u) / len(tks) * 100.0 for (tks, _), u in zip(items, unks, strict=True)])),
                    "oov_token_examples": "|".join(unique_oov[:12]),
                }
            )
    write_csv(out_dir / "transformer_sequence_oov_audit.csv", audit_rows)

    per_seed_overall = []
    per_seed_group = []
    intervention_seed_rows = []

    for seed in SEEDS:
        run_dir = ROOT / f"checkpoints/transformer/seed{seed}"
        config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        vocab = json.loads((run_dir / "vocab.json").read_text(encoding="utf-8"))
        model = build_transformer(config, vocab).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device, weights_only=True))
        model.eval()

        loader = TorchDataLoader(
            TokenInterventionDataset(base_ood, vocab, "baseline"),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=polymer_type_collate,
        )
        y_pred, y_true, names = predict(model, loader, device, forward_batch)
        groups = np.asarray([sample_group(nm) for nm in names])
        blocks = np.asarray([5 if g == "5arm_star" else 6 for g in groups], dtype=np.int64)
        abs_err = np.abs(y_pred - y_true)
        ape = abs_err / np.clip(np.abs(y_true), 1e-12, None) * 100.0

        stem = f"seed{seed}_high_branching"
        write_csv(
            tfm_dir / f"{stem}_predictions.csv",
            [
                {
                    "sample_name": nm,
                    "topology_group": grp,
                    "block_count": int(blk),
                    "y_true": float(yt),
                    "y_pred": float(yp),
                    "abs_error": float(ae),
                    "ape_percent": float(ap),
                }
                for nm, grp, blk, yt, yp, ae, ap in zip(names, groups, blocks, y_true, y_pred, abs_err, ape, strict=True)
            ],
        )

        grp_rows = []
        for grp in GROUPS:
            mask = groups == grp
            row = {"model": "Transformer", "seed": seed, "topology_group": grp, "num_samples": int(mask.sum()), **compute_regression_metrics(y_true[mask], y_pred[mask])}
            grp_rows.append(row)
            per_seed_group.append(row)
        write_csv(tfm_dir / f"{stem}_per_group_metrics.csv", grp_rows)

        overall = compute_regression_metrics(y_true, y_pred)
        per_seed_overall.append({"model": "Transformer", "seed": seed, "num_samples": len(y_true), **overall})
        (tfm_dir / f"{stem}.json").write_text(
            json.dumps({"seed": seed, "num_samples": len(y_true), **overall, "per_group_metrics": grp_rows}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[Transformer] seed {seed}: overall MAPE={overall['MAPE']:.4f}%", flush=True)

        # Causal interventions on in-domain test set vs. high-branching groups.
        id_modes = ("baseline", "mask_chain_label", "mask_block_ids", "mask_endpoint_ids")
        for mode in id_modes:
            bundled_id = ROOT / f"results/source_data/in_domain/transformer/seed{seed}_seed43_independent_predictions.csv"
            if mode == "baseline" and bundled_id.is_file():
                bdf = pd.read_csv(bundled_id)
                yt_id = bdf["true"].to_numpy(dtype=float)
                yp_id = bdf["pred"].to_numpy(dtype=float)
            else:
                ld_id = TorchDataLoader(TokenInterventionDataset(base_id, vocab, mode), batch_size=batch_size, shuffle=False, collate_fn=polymer_type_collate)
                yp_id, yt_id, _ = predict(model, ld_id, device, forward_batch)
            intervention_seed_rows.append(
                {"seed": seed, "evaluation_set": "in_domain_seed43_2k", "intervention": mode, **compute_regression_metrics(yt_id, yp_id)}
            )

        ood_interventions = (
            ("baseline", "baseline", False),
            ("clamp_unseen_positions", "baseline", True),
            ("alias_chain_label", "alias_chain_label", False),
            ("alias_all_oov", "alias_all_oov", False),
            ("clamp_pos_and_alias_all_oov", "alias_all_oov", True),
        )
        for label, tok_mode, clamp_pos in ood_interventions:
            ld_int = TorchDataLoader(TokenInterventionDataset(base_ood, vocab, tok_mode), batch_size=batch_size, shuffle=False, collate_fn=polymer_type_collate)
            orig_pos = model.pos.data.clone()
            if clamp_pos:
                model.pos.data[:, TRAINED_MAX_SEQ_LEN:] = model.pos.data[:, TRAINED_MAX_SEQ_LEN - 1 : TRAINED_MAX_SEQ_LEN]
            try:
                yp_int, yt_int, nms_int = predict(model, ld_int, device, forward_batch)
            finally:
                model.pos.data.copy_(orig_pos)
            grps_int = np.asarray([sample_group(nm) for nm in nms_int])
            for grp in GROUPS:
                mask = grps_int == grp
                intervention_seed_rows.append(
                    {"seed": seed, "evaluation_set": grp, "intervention": label, **compute_regression_metrics(yt_int[mask], yp_int[mask])}
                )

    write_csv(tfm_dir / "per_seed_metrics.csv", per_seed_overall)
    write_csv(out_dir / "transformer_causal_interventions_per_seed.csv", intervention_seed_rows)

    # Summarize causal interventions across five seeds.
    int_df = pd.DataFrame(intervention_seed_rows)
    int_summary = []
    for (ev_set, inter), sub in int_df.groupby(["evaluation_set", "intervention"], sort=False):
        int_summary.append(
            {
                "evaluation_set": ev_set,
                "intervention": inter,
                "MAPE_mean": float(sub["MAPE"].mean()),
                "MAPE_sd": float(sub["MAPE"].std(ddof=1)),
                "R2_mean": float(sub["R2"].mean()),
                "R2_sd": float(sub["R2"].std(ddof=1)),
            }
        )
    write_csv(out_dir / "transformer_causal_interventions_summary.csv", int_summary)
    return per_seed_overall, per_seed_group


def stratify_official_6to10_by_branch_count(out_dir: Path) -> None:
    """Stratify the official 2,500-sample 6-to-10-block predictions by branch-junction count."""
    manifest = pd.read_csv(
        ROOT / "data/architecture_distributions/responses/ood_6to10blocks_response_manifest.csv"
    )
    stores: dict[str, dict[int, dict[str, float]]] = {"GNN": {}, "MLP": {}, "Transformer": {}}
    for seed in SEEDS:
        df_g = pd.read_csv(ROOT / f"results/source_data/block_extrapolation/gnn/seed{seed}/transfer_predictions.csv")
        stores["GNN"][seed] = dict(zip(df_g["sample_name"].astype(str), df_g["y_pred"].astype(float), strict=True))

        npz_m = np.load(ROOT / f"results/source_data/block_extrapolation/mlp/seed{seed}_ood_predictions.npz", allow_pickle=True)
        stores["MLP"][seed] = dict(
            zip([str(x).replace(".yml", "") for x in npz_m["sample_id"]], npz_m["y_pred"].astype(float).reshape(-1), strict=True)
        )

        df_t = pd.read_csv(
            ROOT / f"results/source_data/block_extrapolation/transformer/seed{seed}_transfer_6to10blocks_predictions.csv"
        )
        stores["Transformer"][seed] = dict(
            zip(df_t["sample_name"].astype(str).str.replace(".yml", "", regex=False), df_t["y_pred"].astype(float), strict=True)
        )

    rows = []
    # Pooled across 6-10 blocks and within each fixed block count.
    slices: list[tuple[str, pd.DataFrame]] = []
    for nb in sorted(manifest["n_branch_nodes"].unique()):
        slices.append(("all_6to10", manifest[manifest["n_branch_nodes"] == nb]))
    for blk in range(6, 11):
        for nb in sorted(manifest[manifest["block_count"] == blk]["n_branch_nodes"].unique()):
            sub = manifest[(manifest["block_count"] == blk) & (manifest["n_branch_nodes"] == nb)]
            if len(sub) >= 5:
                slices.append((str(blk), sub))

    for scope, sub in slices:
        nb = int(sub["n_branch_nodes"].iloc[0])
        yt = sub["chiN_star"].to_numpy(dtype=float)
        row: dict[str, object] = {
            "block_count_scope": scope,
            "n_branch_nodes": nb,
            "num_samples": len(sub),
            "mean_block_count": float(sub["block_count"].mean()),
        }
        for model_name in ("GNN", "MLP", "Transformer"):
            seed_metrics = [
                compute_regression_metrics(yt, np.asarray([stores[model_name][s][nm] for nm in sub["sample_name"]], dtype=float))
                for s in SEEDS
            ]
            row[f"{model_name}_MAPE_mean"] = float(np.mean([m["MAPE"] for m in seed_metrics]))
            row[f"{model_name}_MAPE_sd"] = float(np.std([m["MAPE"] for m in seed_metrics], ddof=1))
            row[f"{model_name}_R2_mean"] = float(np.mean([m["R2"] for m in seed_metrics]))
            row[f"{model_name}_R2_sd"] = float(np.std([m["R2"] for m in seed_metrics], ddof=1))
        rows.append(row)

    write_csv(out_dir / "official_6to10_branch_count_stratification.csv", rows)


def main() -> None:
    """Execute full higher-functionality evaluation and mechanism summary export."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_high_branching_records(args.test_dir)
    gnn_overall, gnn_group, gnn_mean_preds = evaluate_gnn_models(args.test_dir, args.output_dir, args.batch_size)
    mlp_overall, mlp_group = evaluate_mlp_models(records, args.output_dir)
    tfm_overall, tfm_group = evaluate_transformer_models_and_interventions(
        records, args.id_dir, args.output_dir, args.batch_size
    )
    export_release_manifests(args.test_dir, records, gnn_mean_preds)
    stratify_official_6to10_by_branch_count(args.output_dir)

    all_overall = gnn_overall + mlp_overall + tfm_overall
    all_group = gnn_group + mlp_group + tfm_group
    write_csv(args.output_dir / "all_models_per_seed_metrics.csv", all_overall)
    write_csv(args.output_dir / "all_models_per_seed_per_group_metrics.csv", all_group)

    group_df = pd.DataFrame(all_group)
    summary_rows = []
    for model_name in ("GNN", "MLP", "Transformer"):
        for grp in GROUPS:
            sub = group_df[(group_df["model"] == model_name) & (group_df["topology_group"] == grp)]
            summary_rows.append(
                {
                    "model": model_name,
                    "topology_group": grp,
                    "num_samples": int(sub["num_samples"].iloc[0]),
                    "MAPE_mean": float(sub["MAPE"].mean()),
                    "MAPE_sd": float(sub["MAPE"].std(ddof=1)),
                    "RMSE_mean": float(sub["RMSE"].mean()),
                    "RMSE_sd": float(sub["RMSE"].std(ddof=1)),
                    "MAE_mean": float(sub["MAE"].mean()),
                    "MAE_sd": float(sub["MAE"].std(ddof=1)),
                    "R2_mean": float(sub["R2"].mean()),
                    "R2_sd": float(sub["R2"].std(ddof=1)),
                    "MaxAE_mean": float(sub["MaxAE"].mean()),
                    "MaxAE_sd": float(sub["MaxAE"].std(ddof=1)),
                }
            )
    write_csv(args.output_dir / "all_models_per_group_summary.csv", summary_rows)
    print("\n=== Five-seed summary by higher-functionality topology group ===", flush=True)
    print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
