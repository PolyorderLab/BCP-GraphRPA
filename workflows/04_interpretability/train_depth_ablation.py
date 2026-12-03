#!/usr/bin/env python3
"""Train controlled 1- to 5-layer GNN models for message-passing depth ablation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "workflows/02_model_selection/supplementary_confirmation"))

import train_single_virtualnode_undirected_freeend_branch_degree as training  # noqa: E402

DEFAULT_ROOT = ROOT / "results/source_data/interpretability/depth_ablation_controlled_bs512"
DEFAULT_TRAIN_DIR = ROOT / "data/datasets/n_train_100k"
DEFAULT_TEST_DIR = ROOT / "data/datasets/n_test_2k_leakage_free_seed42"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--seed", type=int, default=202601)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()

    training.NUM_LAYERS = args.depth
    training.BATCH_SIZE = 512
    training.EPOCHS = 20
    training.TRAIN_DATA_DIR = str(args.train_dir)
    training.TEST_DATA_DIR = str(args.test_dir)
    training.NOTE += (
        f" Controlled mechanism depth ablation: {args.depth} GINE layer(s); "
        "the training set, split, seed, hidden size, optimizer, learning rate, "
        "decoder, and training data are fixed across depths; all controlled models use "
        "batch size 512 and a 20-epoch budget for efficient depth comparison."
    )
    result = args.output_root / f"depth_{args.depth}_seed{args.seed}"
    training.train_one(str(result), seed=args.seed, run_id=args.depth)


if __name__ == "__main__":
    main()
