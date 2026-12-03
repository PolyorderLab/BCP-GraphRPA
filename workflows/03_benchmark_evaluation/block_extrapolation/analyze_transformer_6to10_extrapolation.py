#!/usr/bin/env python3
"""Diagnose why the frozen Transformer extrapolates poorly to 6--10 blocks.

The experiment separates four testable mechanisms: token OOV, unseen learned
positions, reliance on token groups, and layerwise representation drift.
No checkpoint is retrained or modified on disk.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = ROOT / "checkpoints/transformer"
MODEL_CODE = ROOT / "workflows/02_model_selection/transformer/dependencies_handoff/models"
DEFAULT_OOD = ROOT / "data/datasets/6to10blocks_500_each"
DEFAULT_ID = ROOT / "data/datasets/n_test_2k_leakage_free_seed43_independent"
DEFAULT_CACHE = ROOT / "results/cache/transformer_n_train_100k_records.pkl"
DEFAULT_SPLIT = ROOT / "data/splits/block_stratified_nested/nested_train_80000.npz"
DEFAULT_OUTPUT = ROOT / "results/source_data/block_extrapolation/transformer/interpretability_6to10blocks"

sys.path.insert(0, str(MODEL_CODE))
sys.path.insert(0, str(ROOT))

from baseline_common import load_yml_records  # noqa: E402
from train_transformer_polymer_type import (  # noqa: E402
    PolymerTypeDataset,
    PolymerTypeTransformerRegressor,
    UNK_TOKEN,
    polymer_type_collate,
)


ABLATIONS = (
    "baseline",
    "mask_chain_label",
    "mask_block_ids",
    "mask_endpoint_ids",
    "mask_species",
    "zero_fractions",
    "mask_all_structure_ids",
)
POSITION_MODES = ("baseline", "zero_unseen_tail", "repeat_last_trained")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--ood-dir", type=Path, default=DEFAULT_OOD)
    parser.add_argument("--id-dir", type=Path, default=DEFAULT_ID)
    parser.add_argument("--records-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--split-indices", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--reference-size", type=int, default=2000)
    parser.add_argument("--pca-components", type=int, default=32)
    parser.add_argument("--seeds", nargs="*", type=int)
    return parser.parse_args()


def load_ood_records(path: Path) -> list[dict]:
    records = []
    files = sorted(path.glob("[6-9]blocks_sample_*.yml")) + sorted(path.glob("10blocks_sample_*.yml"))
    for yml_path in files:
        with yml_path.open(encoding="utf-8") as handle:
            system = yaml.safe_load(handle)["system"]
        target = float(system["χN_star"])
        records.append({
            "base_name": yml_path.stem,
            "system": system,
            "target_log": float(np.log10(max(target, 1e-6))),
            "target_raw": target,
        })
    counts = Counter(block_count(record) for record in records)
    if counts != Counter({6: 500, 7: 500, 8: 500, 9: 500, 10: 500}):
        raise RuntimeError(f"Unexpected OOD block distribution: {dict(counts)}")
    return records


def block_count(record: dict) -> int:
    return len(record["system"]["components"][0]["blocks"])


def build_model(config: dict, vocab: dict) -> PolymerTypeTransformerRegressor:
    if config.get("architecture", "transformer") != "transformer":
        raise ValueError("This diagnostic requires Transformer checkpoints")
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


class InterventionDataset(Dataset):
    def __init__(self, base: PolymerTypeDataset, mode: str):
        if mode not in ABLATIONS:
            raise ValueError(mode)
        self.base = base
        self.mode = mode
        self.unk_id = base.vocab[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        item = self.base[idx]
        ids = item["ids"].clone()
        numbers = item["numbers"].clone()
        tokens = self.base.sequences[idx][0][: ids.numel()]
        chain_positions = {i + 1 for i, token in enumerate(tokens[:-1]) if token == "LABEL"}
        block_positions = {i for i, token in enumerate(tokens) if re.fullmatch(r"B\d+", token)}
        endpoint_positions = {i for i, token in enumerate(tokens) if re.fullmatch(r"[EJ]\d+", token)}
        species_positions = {i + 1 for i, token in enumerate(tokens[:-1]) if token == "SPECIES"}
        if self.mode == "mask_chain_label":
            selected = chain_positions
        elif self.mode == "mask_block_ids":
            selected = block_positions
        elif self.mode == "mask_endpoint_ids":
            selected = endpoint_positions
        elif self.mode == "mask_species":
            selected = species_positions
        elif self.mode == "mask_all_structure_ids":
            selected = chain_positions | block_positions | endpoint_positions
        else:
            selected = set()
        if selected:
            ids[list(sorted(selected))] = self.unk_id
        if self.mode == "zero_fractions":
            numbers.zero_()
        return {**item, "ids": ids, "numbers": numbers}


def make_dataset(records: list[dict], vocab: dict, config: dict) -> PolymerTypeDataset:
    return PolymerTypeDataset(
        records,
        vocab=vocab,
        order_variant="canonical",
        seed=int(config["seed"]),
        max_len=128,
        numeric_mode="side_channel",
        representation=config.get("representation", "full_topology"),
        canonicalization="strict",
    )


def make_loader(dataset: Dataset, batch_size: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=polymer_type_collate)


def metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    error = y_pred - y_true
    ape = np.abs(error) / np.clip(np.abs(y_true), 1e-12, None) * 100.0
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MAPE": float(ape.mean()),
        "median_APE": float(np.median(ape)),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    predictions, targets, names = [], [], []
    model.eval()
    for batch in loader:
        output = model(batch["ids"].to(device), batch["numbers"].to(device), batch["mask"].to(device))
        predictions.append(output.view(-1).cpu().numpy())
        targets.append(batch["y"].view(-1).numpy())
        names.extend(batch["base_name"])
    return 10 ** np.concatenate(predictions), 10 ** np.concatenate(targets), names


@torch.no_grad()
def extract_cls_layers(model: PolymerTypeTransformerRegressor, loader: DataLoader, device: torch.device) -> tuple[list[np.ndarray], list[str]]:
    # The pre-encoder CLS vector is identical for every sample, so only encoded
    # layer outputs carry sample-dependent information and admit a drift metric.
    collected: list[list[np.ndarray]] = [[] for _ in range(len(model.encoder.layers))]
    names: list[str] = []
    model.eval()
    for batch in loader:
        ids = batch["ids"].to(device)
        numbers = batch["numbers"].to(device)
        mask = batch["mask"].to(device)
        x = model.token_embed(ids)
        if model.number_embed is not None:
            x = x + model.number_embed(numbers)
        if model.pos is not None:
            x = x + model.pos[:, : ids.size(1)]
        for layer_idx, layer in enumerate(model.encoder.layers):
            x = layer(x, src_key_padding_mask=mask)
            collected[layer_idx].append(x[:, 0].cpu().numpy())
        names.extend(batch["base_name"])
    return [np.concatenate(chunks, axis=0) for chunks in collected], names


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_sequences(dataset: PolymerTypeDataset, dataset_name: str, trained_length: int) -> list[dict]:
    rows = []
    vocab = dataset.vocab
    for record, (tokens, _) in zip(dataset.records, dataset.sequences, strict=True):
        unknown = [token for token in tokens if token not in vocab]
        rows.append({
            "dataset": dataset_name,
            "sample_name": record["base_name"],
            "block_count": block_count(record),
            "sequence_length": len(tokens),
            "unknown_token_count": len(unknown),
            "unknown_token_rate": len(unknown) / len(tokens),
            "unknown_tokens": "|".join(unknown),
            "untrained_position_count": max(0, len(tokens) - trained_length),
            "untrained_position_fraction": max(0, len(tokens) - trained_length) / len(tokens),
        })
    return rows


def aggregate_audit(rows: list[dict]) -> list[dict]:
    output = []
    keys = sorted({(row["dataset"], row["block_count"]) for row in rows})
    for dataset, count in keys:
        group = [row for row in rows if row["dataset"] == dataset and row["block_count"] == count]
        output.append({
            "dataset": dataset,
            "block_count": count,
            "num_samples": len(group),
            "mean_sequence_length": float(np.mean([r["sequence_length"] for r in group])),
            "mean_unknown_token_count": float(np.mean([r["unknown_token_count"] for r in group])),
            "mean_unknown_token_rate": float(np.mean([r["unknown_token_rate"] for r in group])),
            "mean_untrained_position_count": float(np.mean([r["untrained_position_count"] for r in group])),
            "mean_untrained_position_fraction": float(np.mean([r["untrained_position_fraction"] for r in group])),
        })
    return output


def position_context(model: PolymerTypeTransformerRegressor, mode: str, trained_length: int):
    class PositionContext:
        def __enter__(self_inner):
            if model.pos is None:
                raise ValueError("Position counterfactual requires position embeddings")
            self_inner.original = model.pos.detach().clone()
            if mode == "zero_unseen_tail":
                model.pos.data[:, trained_length:].zero_()
            elif mode == "repeat_last_trained":
                model.pos.data[:, trained_length:] = model.pos.data[:, trained_length - 1 : trained_length]
            elif mode != "baseline":
                raise ValueError(mode)
            return self_inner

        def __exit__(self_inner, exc_type, exc_value, traceback):
            model.pos.data.copy_(self_inner.original)
    return PositionContext()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading records...", flush=True)
    ood_records = load_ood_records(args.ood_dir)
    id_records = load_yml_records(str(args.id_dir), task_type="chiN")
    with args.records_cache.open("rb") as handle:
        cache = pickle.load(handle)
    all_train_records = cache["records"] if isinstance(cache, dict) else cache
    split = np.load(args.split_indices)
    split_key = "train_indices" if "train_indices" in split else "train_index"
    train_indices = np.asarray(split[split_key], dtype=np.int64)
    rng = np.random.default_rng(20260829)
    selected = rng.choice(train_indices, size=min(args.reference_size, len(train_indices)), replace=False)
    reference_records = [all_train_records[int(idx)] for idx in selected]
    train_max_blocks = max(block_count(all_train_records[int(idx)]) for idx in train_indices)

    run_dirs = sorted(args.model_root.glob("seed20*"))
    if args.seeds:
        allowed = set(args.seeds)
        run_dirs = [path for path in run_dirs if int(path.name.removeprefix("seed")) in allowed]
    if not run_dirs:
        raise RuntimeError("No checkpoint directories selected")

    first_config = json.loads((run_dirs[0] / "run_config.json").read_text(encoding="utf-8"))
    first_vocab = json.loads((run_dirs[0] / "vocab.json").read_text(encoding="utf-8"))
    reference_probe = make_dataset(reference_records, first_vocab, first_config)
    trained_length = max(len(tokens) for tokens, _ in reference_probe.sequences)
    if train_max_blocks != 5 or trained_length != 64:
        raise RuntimeError(f"Expected train maximum (5 blocks, 64 tokens), got ({train_max_blocks}, {trained_length})")

    audit_rows = audit_sequences(make_dataset(id_records, first_vocab, first_config), "in_domain_2to5", trained_length)
    audit_rows += audit_sequences(make_dataset(ood_records, first_vocab, first_config), "ood_6to10", trained_length)
    write_csv(args.output_dir / "sequence_audit_samples.csv", audit_rows)
    write_csv(args.output_dir / "sequence_audit_by_block.csv", aggregate_audit(audit_rows))

    ablation_rows: list[dict] = []
    position_rows: list[dict] = []
    position_norm_rows: list[dict] = []
    drift_rows: list[dict] = []
    correlation_rows: list[dict] = []

    for run_dir in run_dirs:
        config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        vocab = json.loads((run_dir / "vocab.json").read_text(encoding="utf-8"))
        seed = int(config["seed"])
        print(f"seed {seed}: constructing datasets", flush=True)
        datasets = {
            "in_domain_2to5": make_dataset(id_records, vocab, config),
            "ood_6to10": make_dataset(ood_records, vocab, config),
        }
        reference_dataset = make_dataset(reference_records, vocab, config)
        model = build_model(config, vocab).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pth", weights_only=True, map_location=device))
        model.eval()

        if model.pos is not None:
            norms = torch.linalg.vector_norm(model.pos.detach().cpu()[0], dim=1).numpy()
            for region, values in (("trained_0to63", norms[:trained_length]), ("unseen_64to127", norms[trained_length:])):
                position_norm_rows.append({
                    "seed": seed,
                    "region": region,
                    "num_positions": len(values),
                    "mean_norm": float(values.mean()),
                    "std_norm": float(values.std(ddof=1)),
                    "min_norm": float(values.min()),
                    "max_norm": float(values.max()),
                })

        baseline_ood = None
        baseline_ood_true = None
        baseline_ood_names = None
        for dataset_name, dataset in datasets.items():
            for ablation in ABLATIONS:
                loader = make_loader(InterventionDataset(dataset, ablation), args.batch_size)
                y_pred, y_true, names = predict(model, loader, device)
                values = metric_values(y_true, y_pred)
                ablation_rows.append({
                    "seed": seed,
                    "dataset": dataset_name,
                    "ablation": ablation,
                    "num_samples": len(y_true),
                    **values,
                })
                if dataset_name == "ood_6to10" and ablation == "baseline":
                    baseline_ood, baseline_ood_true, baseline_ood_names = y_pred, y_true, names
            print(f"seed {seed}: {dataset_name} ablations done", flush=True)

        ood_loader = make_loader(datasets["ood_6to10"], args.batch_size)
        for mode in POSITION_MODES:
            with position_context(model, mode, trained_length):
                y_pred, y_true, names = predict(model, ood_loader, device)
            counts = np.asarray([block_count(record) for record in ood_records])
            for count in sorted(set(counts.tolist())):
                keep = counts == count
                position_rows.append({
                    "seed": seed,
                    "position_mode": mode,
                    "block_count": count,
                    "num_samples": int(keep.sum()),
                    **metric_values(y_true[keep], y_pred[keep]),
                })
        print(f"seed {seed}: position counterfactuals done", flush=True)

        reference_layers, _ = extract_cls_layers(model, make_loader(reference_dataset, args.batch_size), device)
        id_layers, _ = extract_cls_layers(model, make_loader(datasets["in_domain_2to5"], args.batch_size), device)
        ood_layers, ood_names = extract_cls_layers(model, ood_loader, device)
        if ood_names != baseline_ood_names:
            raise RuntimeError("OOD representation and prediction orders differ")
        ood_ape = np.abs(baseline_ood - baseline_ood_true) / np.clip(np.abs(baseline_ood_true), 1e-12, None) * 100
        id_counts = np.asarray([block_count(record) for record in id_records])
        ood_counts = np.asarray([block_count(record) for record in ood_records])
        for layer_idx, (ref_x, id_x, ood_x) in enumerate(zip(reference_layers, id_layers, ood_layers, strict=True), start=1):
            scaler = StandardScaler().fit(ref_x)
            ref_scaled = scaler.transform(ref_x)
            components = min(args.pca_components, ref_scaled.shape[0] - 1, ref_scaled.shape[1])
            pca = PCA(n_components=components, whiten=True, random_state=20260829).fit(ref_scaled)
            ref_reduced = pca.transform(ref_scaled)
            neighbors = NearestNeighbors(n_neighbors=10, metric="euclidean").fit(ref_reduced)
            id_distance = neighbors.kneighbors(
                pca.transform(scaler.transform(id_x)), return_distance=True
            )[0].mean(axis=1) / np.sqrt(components)
            ood_distance = neighbors.kneighbors(
                pca.transform(scaler.transform(ood_x)), return_distance=True
            )[0].mean(axis=1) / np.sqrt(components)
            for dataset_name, counts, distances in (
                ("in_domain_2to5", id_counts, id_distance),
                ("ood_6to10", ood_counts, ood_distance),
            ):
                for count in sorted(set(counts.tolist())):
                    values = distances[counts == count]
                    drift_rows.append({
                        "seed": seed,
                        "dataset": dataset_name,
                        "layer": layer_idx,
                        "block_count": int(count),
                        "num_samples": len(values),
                        "mean_drift": float(values.mean()),
                        "std_drift": float(values.std(ddof=1)),
                        "median_drift": float(np.median(values)),
                    })
            rho, p_value = spearmanr(ood_distance, ood_ape)
            correlation_rows.append({
                "seed": seed,
                "layer": layer_idx,
                "spearman_rho_drift_vs_ape": float(rho),
                "p_value": float(p_value),
                "num_samples": len(ood_ape),
            })
        print(f"seed {seed}: layerwise drift done", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(args.output_dir / "causal_ablation_metrics.csv", ablation_rows)
    write_csv(args.output_dir / "position_counterfactual_per_block.csv", position_rows)
    write_csv(args.output_dir / "position_embedding_norms.csv", position_norm_rows)
    write_csv(args.output_dir / "layerwise_representation_drift.csv", drift_rows)
    write_csv(args.output_dir / "drift_error_spearman.csv", correlation_rows)
    config_out = {
        "model_root": str(args.model_root.resolve()),
        "ood_dir": str(args.ood_dir.resolve()),
        "id_dir": str(args.id_dir.resolve()),
        "records_cache": str(args.records_cache.resolve()),
        "split_indices": str(args.split_indices.resolve()),
        "seeds": [int(json.loads((p / "run_config.json").read_text(encoding="utf-8"))["seed"]) for p in run_dirs],
        "reference_size": len(reference_records),
        "pca_components": args.pca_components,
        "trained_max_blocks": train_max_blocks,
        "trained_max_sequence_length": trained_length,
        "ablation_semantics": {
            "mask_chain_label": "replace token after LABEL with UNK",
            "mask_block_ids": "replace B<number> identifiers with UNK",
            "mask_endpoint_ids": "replace E<number>/J<number> identifiers with UNK",
            "mask_species": "replace species token after SPECIES with UNK",
            "zero_fractions": "zero the two-dimensional numeric side channel",
            "mask_all_structure_ids": "union of chain label, block ID and endpoint ID masks",
        },
        "drift_metric": "mean 10-nearest-training-neighbor distance divided by sqrt(d) in whitened PCA coordinates; scaler, PCA and neighbors use only the training reference",
    }
    (args.output_dir / "experiment_config.json").write_text(json.dumps(config_out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
