#!/usr/bin/env python3
"""Partition raw 2- to 5-block copolymer samples into disjoint training and test pools.

Splits paired MAT and YAML records evenly across block counts into a 100k
development pool and a 20k candidate test pool, with optional nested training
subsets and a 2k test split when requested via CLI flags.
"""

import os
import sys
import random
import shutil
import yaml
import pickle
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import argparse

# Define default directory paths, block-count strata, and pool sizes.
SOURCE_DIR = str(Path(__file__).resolve().parents[1] / "datasets/raw_2to5")
BASE_DEST  = str(Path(__file__).resolve().parents[1] / "datasets")
CACHE_FILE = os.path.join(BASE_DEST, ".chiNlimited_samples_cache.pkl")

TRAIN_POOL_DIR  = os.path.join(BASE_DEST, "nqc_train_pool")
TEST_POOL_DIR   = os.path.join(BASE_DEST, "nqc_test_pool")

# Configure per-block-count sample quotas for test and training pools.
N_BLOCKS_VALUES = [2, 3, 4, 5]
SAMPLES_PER_BLOCK_TEST_POOL = 5000
SAMPLES_PER_BLOCK_TRAIN_POOL = 25000

# Configure target sizes for optional nested training subsets.
TRAIN_TARGET_SIZES = [
    1000, 2000, 3000, 4000, 5000,
    6000, 7000, 8000, 9000, 10000,
    20000, 30000, 40000, 50000,
    60000, 70000, 80000, 90000, 100000,
]

# Set default sample size for the optional held-out test subset.
FINAL_TEST_SIZE = 2000

SEED = 42


class SampleInfo:
    """Store file paths, block count, topology label, and RPA targets for one sample."""

    __slots__ = ('mat_path', 'yml_path', 'n_blocks', 'topology',
                 'k_star', 'chiN_star', 'fA')

    def __init__(self, mat_path, yml_path, n_blocks, topology,
                 k_star, chiN_star, fA):
        self.mat_path   = mat_path
        self.yml_path  = yml_path
        self.n_blocks  = n_blocks
        self.topology  = topology
        self.k_star    = k_star
        self.chiN_star = chiN_star
        self.fA        = fA


def extract_block_count(topology: str) -> int:
    """Parse the integer block count from a topology identifier string."""
    if 'blocks' in topology:
        parts = topology.replace('Random_', '').replace('blocks', '')
        try:
            return int(parts)
        except ValueError:
            return 0
    return 0


def extract_fA(data: dict) -> float:
    """Sum A-segment block volume fractions from a parsed YAML configuration."""
    try:
        blocks = data.get('system', {}).get('components', [{}])[0].get('blocks', [])
        fA = 0.0
        for block in blocks:
            if 'segment' in block and 'A' in str(block['segment']):
                fA += block.get('length', 0.0)
        return fA
    except Exception:
        return 0.0


def process_single_file(yml_path: Path) -> tuple:
    """Load metadata from one YAML record when its paired MAT file exists."""
    mat_path = yml_path.with_suffix('.mat')
    if not mat_path.exists():
        return None

    try:
        with open(yml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        system   = data.get('system', {})
        topology = system.get('topology', '')
        n_blocks = extract_block_count(topology)

        if n_blocks == 0:
            return None

        fA       = extract_fA(data)
        k_star   = system.get('k_star', 0.0)
        chiN_star = system.get('χN_star', 0.0)

        return (n_blocks, SampleInfo(
            str(mat_path), str(yml_path), n_blocks,
            topology, k_star, chiN_star, fA
        ))
    except Exception:
        return None


def scan_dataset(source_dir: str, n_workers: int = 16) -> dict:
    """Scan a directory tree in parallel and group valid samples by block count."""
    source_path = Path(source_dir)
    samples_by_nblocks = defaultdict(list)
    lock = threading.Lock()
    processed = 0

    yml_files = list(source_path.glob("**/*.yml"))
    total_files = len(yml_files)
    print(f"  Scanning directory: {source_dir}")
    print(f"  Found {total_files} YAML files")

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(process_single_file, y): y for y in yml_files}
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                n_blocks, sample = result
                with lock:
                    samples_by_nblocks[n_blocks].append(sample)
            processed += 1
            if processed % 10000 == 0 or processed == total_files:
                sys.stdout.write(f"\r    Progress: {processed}/{total_files}  ")
                sys.stdout.flush()

    print()
    return dict(samples_by_nblocks)


def stratified_uniform_sample(
    samples_by_nblocks: dict,
    total_target: int,
    seed: int = 42
) -> list:
    """Sample equal numbers of records per block count with deficit backfilling."""
    random.seed(seed)
    n_blocks_list = sorted(samples_by_nblocks.keys())
    n_categories  = len(n_blocks_list)

    base_per_cat  = total_target // n_categories
    remainder      = total_target %  n_categories

    selected = []
    for i, nb in enumerate(n_blocks_list):
        n_take = base_per_cat + (1 if i < remainder else 0)
        n_take = min(n_take, len(samples_by_nblocks[nb]))
        chosen = random.sample(samples_by_nblocks[nb], n_take)
        selected.extend(chosen)

    # Backfill any remaining quota from unselected samples.
    if len(selected) < total_target:
        deficit     = total_target - len(selected)
        all_ids     = set(range(len(s)))
        chosen_ids  = {id(s) for s in selected}
        remaining   = [s for s in samples_by_nblocks[nb]
                       for nb in n_blocks_list
                       if id(s) not in chosen_ids]
        if remaining:
            selected.extend(random.sample(remaining, min(deficit, len(remaining))))

    if len(selected) > total_target:
        selected = random.sample(selected, total_target)

    return selected


def stratified_uniform_sample_from_pool(
    pool_by_nblocks: dict,
    total_target: int,
    seed: int = 42
) -> list:
    """Sample equal numbers of records per block count from a pre-grouped pool."""
    random.seed(seed)
    n_blocks_list = sorted(pool_by_nblocks.keys())
    n_categories  = len(n_blocks_list)

    base_per_cat = total_target // n_categories
    remainder    = total_target %  n_categories

    selected = []
    for i, nb in enumerate(n_blocks_list):
        n_take = base_per_cat + (1 if i < remainder else 0)
        pool   = pool_by_nblocks[nb]
        n_take = min(n_take, len(pool))
        selected.extend(random.sample(pool, n_take))

    if len(selected) < total_target:
        deficit   = total_target - len(selected)
        chosen_ids = {id(s) for s in selected}
        remaining  = [s for nb in n_blocks_list
                      for s in pool_by_nblocks[nb]
                      if id(s) not in chosen_ids]
        if remaining:
            selected.extend(random.sample(remaining, min(deficit, len(remaining))))

    return selected


def copy_samples(samples: list, dest_dir: str) -> None:
    """Copy paired MAT and YAML files into a flat destination directory."""
    os.makedirs(dest_dir, exist_ok=True)
    for i, sample in enumerate(samples):
        mat_src = sample.mat_path
        yml_src = sample.yml_path

        # Prefix output filenames with the block count to prevent collisions.
        orig_name = Path(mat_src).stem
        new_name  = f"{sample.n_blocks}blocks_{orig_name}"
        shutil.copy2(mat_src, os.path.join(dest_dir, f"{new_name}.mat"))
        shutil.copy2(yml_src, os.path.join(dest_dir, f"{new_name}.yml"))

        if (i + 1) % 5000 == 0 or (i + 1) == len(samples):
            print(f"    Copy progress: {i + 1}/{len(samples)}")


def count_by_blocks(directory: str) -> dict:
    """Count YAML records in a directory grouped by their filename block prefix."""
    counts = defaultdict(int)
    for root, dirs, files in os.walk(directory):
        for f in files:
            if f.endswith('.yml'):
                # Parse leading block-count token from flattened sample filenames.
                parts = f.split('_')
                if parts:
                    block_str = parts[0].replace('blocks', '')
                    try:
                        nb = int(block_str)
                        counts[nb] += 1
                    except ValueError:
                        pass
    return dict(counts)


def print_block_distribution(title: str, samples_or_counts, is_counts=False):
    """Print total and per-block-count sample tallies."""
    if is_counts:
        counts = samples_or_counts
    else:
        counts = defaultdict(int)
        for s in samples_or_counts:
            counts[s.n_blocks] += 1
        counts = dict(counts)

    total = sum(counts.values())
    print(f"\n{title}")
    print(f"  Total: {total}")
    for nb in sorted(counts.keys()):
        print(f"    {nb}-blocks: {counts[nb]}")


def step1_split_pools(samples_by_nblocks: dict, seed: int = 42):
    """Partition raw samples into disjoint 20k test and 100k training pools on disk."""
    print("\n" + "=" * 60)
    print("Step 1: Splitting Test Pool (20k) & Train Pool (100k)")
    print("=" * 60)

    random.seed(seed)

    test_pool_samples  = []
    train_pool_samples = []

    for nb in sorted(samples_by_nblocks.keys()):
        pool = sorted(samples_by_nblocks[nb], key=lambda sample: sample.yml_path)
        if len(pool) < SAMPLES_PER_BLOCK_TEST_POOL + SAMPLES_PER_BLOCK_TRAIN_POOL:
            raise ValueError(f'Insufficient samples for {nb} blocks')
        random.shuffle(pool)

        test_pool  = pool[:SAMPLES_PER_BLOCK_TEST_POOL]
        train_pool = pool[SAMPLES_PER_BLOCK_TEST_POOL:SAMPLES_PER_BLOCK_TEST_POOL + SAMPLES_PER_BLOCK_TRAIN_POOL]

        test_pool_samples.extend(test_pool)
        train_pool_samples.extend(train_pool)

        print(f"  {nb}-blocks: test_pool={len(test_pool)}, train_pool={len(train_pool)}")

    print(f"\n  Summary: test_pool={len(test_pool_samples)}, train_pool={len(train_pool_samples)}")

    # Persist disjoint test and training pools to disk.
    print(f"\n  Saving test pool to {TEST_POOL_DIR}")
    copy_samples(test_pool_samples, TEST_POOL_DIR)
    copy_samples(train_pool_samples, TRAIN_POOL_DIR)

    return test_pool_samples, train_pool_samples


def step2_sample_train_sets(train_pool_samples: list, seed: int = 42):
    """Sample block-balanced nested training subsets from the training pool."""
    print("\n" + "=" * 60)
    print("Step 2: Sampling Training Subsets from Train Pool (1k-100k)")
    print("=" * 60)

    # Group training pool records by block count.
    train_pool_by_nb = defaultdict(list)
    for s in train_pool_samples:
        train_pool_by_nb[s.n_blocks].append(s)

    for target_size in TRAIN_TARGET_SIZES:
        dest_dir = os.path.join(BASE_DEST, f"nqc_train_{target_size // 1000}k"
                                if target_size % 1000 == 0 and target_size >= 1000
                                else f"nqc_train_{target_size}")

        # Skip subset generation when the destination directory is already populated.
        if os.path.exists(dest_dir):
            existing = len([f for f in os.listdir(dest_dir) if f.endswith('.yml')])
            if existing >= target_size * 0.98:
                print(f"  [Skip] {os.path.basename(dest_dir)} already exists ({existing} samples)")
                continue

        print(f"\n  Sampling {target_size:,} -> {os.path.basename(dest_dir)}")
        selected = stratified_uniform_sample_from_pool(
            train_pool_by_nb, target_size, seed=seed
        )
        print(f"    Selected: {len(selected)}")
        copy_samples(selected, dest_dir)
        print(f"    Saved: {dest_dir}")

    print("\n  Step 2 complete.")


def step3_sample_test_set(test_pool_samples: list, seed: int = 42):
    """Sample a block-balanced 2k test set from the saved 20k test pool."""
    print("\n" + "=" * 60)
    print("Step 3: Sampling Final Test Set (2k) from Test Pool (20k)")
    print("=" * 60)

    dest_dir = os.path.join(BASE_DEST, "nqc_test_2k")

    if os.path.exists(dest_dir):
        existing = len([f for f in os.listdir(dest_dir) if f.endswith('.yml')])
        if existing >= FINAL_TEST_SIZE * 0.98:
            print(f"  [Skip] nqc_test_2k already exists ({existing} samples)")
            return

    # Reload saved test-pool YAML metadata grouped by block count.
    print(f"  Rescanning test pool directory: {TEST_POOL_DIR}")
    test_pool_by_nb = defaultdict(list)

    for root, dirs, files in os.walk(TEST_POOL_DIR):
        for fname in files:
            if not fname.endswith('.yml'):
                continue
            # Extract block count from the leading filename prefix.
            parts = fname.split('_')
            if not parts:
                continue
            block_str = parts[0].replace('blocks', '')
            try:
                nb = int(block_str)
            except ValueError:
                continue
            yml_path = os.path.join(root, fname)
            mat_path = yml_path.replace('.yml', '.mat')
            try:
                with open(yml_path, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                system   = data.get('system', {})
                topology = system.get('topology', '')
                fA      = extract_fA(data)
                k_star  = system.get('k_star', 0.0)
                chiN_star = system.get('χN_star', 0.0)
                sample = SampleInfo(
                    mat_path, yml_path, nb,
                    topology, k_star, chiN_star, fA
                )
                test_pool_by_nb[nb].append(sample)
            except Exception:
                pass

    for nb in sorted(test_pool_by_nb):
        print(f"    {nb}-blocks: {len(test_pool_by_nb[nb])} available samples")

    selected = stratified_uniform_sample_from_pool(
        test_pool_by_nb, FINAL_TEST_SIZE, seed=seed
    )
    print(f"  Selected: {len(selected)}")
    copy_samples(selected, dest_dir)
    print(f"  Done: {dest_dir}")


def main():
    """Parse CLI arguments and execute stratified pool and subset sampling."""
    global SOURCE_DIR, BASE_DEST, CACHE_FILE, TRAIN_POOL_DIR, TEST_POOL_DIR, SEED
    global SAMPLES_PER_BLOCK_TRAIN_POOL, SAMPLES_PER_BLOCK_TEST_POOL
    parser = argparse.ArgumentParser(description='Select development and candidate pools from raw paired samples')
    parser.add_argument('--source-dir', default=SOURCE_DIR)
    parser.add_argument('--output-dir', default=BASE_DEST)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-per-block', type=int, default=25000)
    parser.add_argument('--pool-per-block', type=int, default=5000)
    parser.add_argument('--legacy-subsets', action='store_true', help='Also run historical noncanonical training-size sampling')
    args = parser.parse_args()
    SOURCE_DIR, BASE_DEST, SEED = args.source_dir, args.output_dir, args.seed
    SAMPLES_PER_BLOCK_TRAIN_POOL = args.train_per_block
    SAMPLES_PER_BLOCK_TEST_POOL = args.pool_per_block
    if not Path(SOURCE_DIR).is_dir() or min(args.train_per_block, args.pool_per_block) < 1:
        parser.error('Source directory must exist and counts must be positive')
    TRAIN_POOL_DIR = os.path.join(BASE_DEST, 'n_train_100k' if args.train_per_block == 25000 else 'development')
    TEST_POOL_DIR = os.path.join(BASE_DEST, 'n_test_pool')
    if any(Path(p).exists() for p in (TRAIN_POOL_DIR, TEST_POOL_DIR)):
        parser.error('Output pool already exists; choose another output directory')
    Path(BASE_DEST).mkdir(parents=True, exist_ok=True)
    CACHE_FILE = os.path.join(BASE_DEST, '.chiNlimited_samples_cache.pkl')
    # Scan the requested source directory freshly on each invocation.

    print("=" * 60)
    print("Unified Stratified Dataset Sampling")
    print(f"Source: {SOURCE_DIR} -> {BASE_DEST}")
    print("=" * 60)

    # Scan raw paired MAT and YAML records.
    samples_by_nblocks = scan_dataset(SOURCE_DIR, n_workers=16)

    for nb in sorted(samples_by_nblocks.keys()):
        print(f"    {nb}-blocks: {len(samples_by_nblocks[nb])}")

    # Partition into disjoint test and training pools.
    test_pool, train_pool = step1_split_pools(samples_by_nblocks, seed=SEED)

    # Optionally generate historical nested training subsets.
    if args.legacy_subsets:
        step2_sample_train_sets(train_pool, seed=SEED)

    # Optionally generate historical 2k test subset.
    if args.legacy_subsets:
        step3_sample_test_set(test_pool, seed=SEED)

    # Print final per-block sample counts across generated directories.
    print("\n" + "=" * 60)
    print("Final Report: Sample Counts by Block Count")
    print("=" * 60)

    print("\nTrain Pool (100k):")
    counts = defaultdict(int)
    for s in train_pool:
        counts[s.n_blocks] += 1
    for nb in sorted(counts):
        print(f"    {nb}-blocks: {counts[nb]}")
    print(f"    Total: {len(train_pool)}")

    print("\nTest Pool (20k):")
    counts = defaultdict(int)
    for s in test_pool:
        counts[s.n_blocks] += 1
    for nb in sorted(counts):
        print(f"    {nb}-blocks: {counts[nb]}")
    print(f"    Total: {len(test_pool)}")

    for target_size in TRAIN_TARGET_SIZES:
        name = f"nqc_train_{target_size // 1000}k" if target_size % 1000 == 0 and target_size >= 1000 else f"nqc_train_{target_size}"
        d = os.path.join(BASE_DEST, name)
        if os.path.exists(d):
            c = count_by_blocks(d)
            total = sum(c.values())
            print(f"\n{name} ({total:,}):")
            for nb in sorted(c):
                print(f"    {nb}-blocks: {c[nb]}")

    d_test2k = os.path.join(BASE_DEST, "nqc_test_2k")
    if os.path.exists(d_test2k):
        c = count_by_blocks(d_test2k)
        total = sum(c.values())
        print(f"\nnqc_test_2k ({total:,}):")
        for nb in sorted(c):
            print(f"    {nb}-blocks: {c[nb]}")

    print("\n" + "=" * 60)
    print("All sampling steps complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
