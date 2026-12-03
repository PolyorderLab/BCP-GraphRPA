#!/usr/bin/env python3
"""Audit whether a label-free canonical graph order can retain C2 checkpoints.

The C2 parser stores every graph in 32 rows: connected physical nodes followed
by zero padding.  This script uses only topology and directed edge attributes
to choose a canonical ordering of physical nodes, then asks two necessary
questions:

1. Is the original active-node order already canonical (so frozen checkpoints
   would receive their training layout)?
2. Does the canonical representation recover exactly after a random permutation
   of all 32 slots (physical nodes and padding alike)?
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TEST_CACHE = ROOT / "data/interpretability/seed43/seed43_parsed_graphs.pt"
TRAIN_CACHE = ROOT / "results/cache/n_train_100k_chiN_data.pt"
TRAIN_INDICES = ROOT / "data/splits/block_stratified_nested/nested_train_80000.npz"
OUTPUT = ROOT / "results/source_data/interpretability/canonical_indexing_audit"


def active_nodes(data) -> list[int]:
    return sorted(set(int(v) for v in data.edge_index.reshape(-1).tolist()))


def canonical_dense(data) -> tuple[tuple[int, ...], np.ndarray]:
    """Return label-free lexicographically minimal colored adjacency matrix.

    ``order`` is new-index -> old-index.  Tied orders yield the same dense
    matrix; downstream canonicalization sorts edge columns as well, therefore
    ties cannot leak the incoming node labels.
    """
    nodes = active_nodes(data)
    n = len(nodes)
    old_to_local = {node: i for i, node in enumerate(nodes)}
    # (present, f_A, A/B) keeps absent edges distinguishable from a zero-valued
    # edge attribute and uses precisely the topology/edge information available
    # to C2 after its zero-node-feature wrapper.
    dense = np.zeros((n, n, 3), dtype=np.float64)
    for col, (src, dst) in enumerate(data.edge_index.t().tolist()):
        i, j = old_to_local[int(src)], old_to_local[int(dst)]
        dense[i, j, 0] = 1.0
        dense[i, j, 1:] = data.edge_attr[col].detach().cpu().numpy()
    best_signature, best_order, best_dense = None, None, None
    for order in itertools.permutations(range(n)):
        candidate = dense[np.ix_(order, order, range(3))]
        signature = tuple(candidate.reshape(-1).tolist())
        if best_signature is None or signature < best_signature:
            best_signature, best_order, best_dense = signature, order, candidate
    return tuple(nodes[i] for i in best_order), best_dense


def canonical_representation(data) -> tuple[np.ndarray, np.ndarray]:
    """Canonical C2-relevant 32-slot topology, with a deterministic edge order."""
    _order, dense = canonical_dense(data)
    n = dense.shape[0]
    edge_rows = []
    for src in range(n):
        for dst in range(n):
            if dense[src, dst, 0] == 1.0:
                edge_rows.append((src, dst, dense[src, dst, 1], dense[src, dst, 2]))
    edge_index = np.asarray([(src, dst) for src, dst, _, _ in edge_rows], dtype=np.int64).T
    edge_attr = np.asarray([(f_a, kind) for _, _, f_a, kind in edge_rows], dtype=np.float32)
    return edge_index, edge_attr


def original_is_canonical(data) -> bool:
    nodes = active_nodes(data)
    if nodes != list(range(len(nodes))):
        return False
    _order, canonical = canonical_dense(data)
    n = len(nodes)
    raw = np.zeros((n, n, 3), dtype=np.float64)
    for col, (src, dst) in enumerate(data.edge_index.t().tolist()):
        raw[int(src), int(dst), 0] = 1.0
        raw[int(src), int(dst), 1:] = data.edge_attr[col].detach().cpu().numpy()
    return bool(np.array_equal(raw, canonical))


def permute_all_slots(data, rng: np.random.Generator):
    out = data.clone()
    slots = int(data.x.size(0))
    new_to_old = torch.as_tensor(rng.permutation(slots), dtype=torch.long)
    old_to_new = torch.empty(slots, dtype=torch.long)
    old_to_new[new_to_old] = torch.arange(slots, dtype=torch.long)
    out.x = data.x[new_to_old].clone()
    out.edge_index = old_to_new[data.edge_index].clone()
    return out


def audit(name: str, data: list, rng: np.random.Generator) -> dict:
    by_size = defaultdict(lambda: {"n": 0, "old_order_is_canonical": 0, "permutation_recovered": 0})
    prefix_violations = 0
    for graph in data:
        nodes = active_nodes(graph)
        n = len(nodes)
        item = by_size[n]; item["n"] += 1
        if nodes != list(range(n)):
            prefix_violations += 1
        if original_is_canonical(graph):
            item["old_order_is_canonical"] += 1
        base = canonical_representation(graph)
        relabeled = canonical_representation(permute_all_slots(graph, rng))
        if all(np.array_equal(a, b) for a, b in zip(base, relabeled)):
            item["permutation_recovered"] += 1
    rows = []
    for n, item in sorted(by_size.items()):
        rows.append({
            "active_nodes": n, **item,
            "old_order_is_canonical_rate": item["old_order_is_canonical"] / item["n"],
            "permutation_recovery_rate": item["permutation_recovered"] / item["n"],
        })
    return {"name": name, "n_graphs": len(data), "nonprefix_active_node_layouts": prefix_violations, "by_active_nodes": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-cache", type=Path, default=TEST_CACHE)
    parser.add_argument("--train-cache", type=Path, default=TRAIN_CACHE)
    parser.add_argument("--train-indices", type=Path, default=TRAIN_INDICES)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--test-sample", type=int, default=None,
                        help="Deterministic evenly-spaced test subset; default audits all 2,000.")
    parser.add_argument("--train-sample", type=int, default=2000)
    parser.add_argument("--rng-seed", type=int, default=20260904)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.rng_seed)
    test = torch.load(args.test_cache, map_location="cpu", weights_only=False)
    if args.test_sample is not None:
        test = [test[int(i)] for i in np.linspace(0, len(test) - 1, min(args.test_sample, len(test)), dtype=int)]
    if args.train_sample:
        train_all = torch.load(args.train_cache, map_location="cpu", weights_only=False)
        split = np.load(args.train_indices)
        key = "train_index" if "train_index" in split else "train_indices"
        indices = split[key]
        # Deterministic evenly-spaced coverage of the exact 80k nested training set.
        chosen = indices[np.linspace(0, len(indices) - 1, min(args.train_sample, len(indices)), dtype=int)]
        train = [train_all[int(i)] for i in chosen]
        train_result = audit("nested_80k_train_deterministic_sample", train, rng)
        full_train_size = len(indices)
    else:
        train_result, full_train_size = None, None
    results = {
        "canonicalizer": "lexicographically minimal directed adjacency with (edge_present, f_A, A/B); physical nodes are canonicalized and placed in leading slots, all padding is excluded.",
        "rng_seed": args.rng_seed,
        "test": audit("seed43_independent_test", test, rng),
        "train_sample": train_result,
        "train_sample_size": 0 if train_result is None else len(train),
        "full_nested_train_size": full_train_size,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "by_active_node_count.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "active_nodes", "n", "old_order_is_canonical", "old_order_is_canonical_rate", "permutation_recovered", "permutation_recovery_rate"])
        writer.writeheader()
        for split in ("test", "train_sample"):
            if results[split] is None:
                continue
            for row in results[split]["by_active_nodes"]:
                writer.writerow({"split": split, **row})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
