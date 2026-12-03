#!/usr/bin/env python3
"""
Unified Stratified Dataset Sampling Script

Dataset splitting workflow:

  Step 1: Split 120k raw samples into a 20k test pool + 100k train pool
           - 5,000 samples per block count (2/3/4/5 blocks) -> test pool (20k)
           - 25,000 samples per block count (2/3/4/5 blocks) -> train pool (100k)
           - Random sampling with seed=42

  Step 2 (legacy optional): Sample nested training subsets from the 100k train pool
           - Sizes: 1k, 2k, 3k, 4k, 5k, 6k, 7k, 8k, 9k, 10k,
                    20k, 30k, 40k, 50k, 60k, 70k, 80k, 90k, 100k
           - Balanced evenly across the four block counts
           - e.g., 10k -> 2,500 per block count; 100k -> 25,000 per block count

  Step 3 (legacy optional): Sample a 2k test set from the 20k test pool
           - 500 samples per block count (2,000 total)

Input:  data/datasets/raw_2to5/
        (subdirectories 2blocks/, 3blocks/, 4blocks/, 5blocks/, 30,000 .mat+.yml each)

Output: data/datasets/
        - n_train_100k/ (or development/)  (100k training pool, flattened)
        - n_test_pool/                     (20k candidate test pool, flattened)
        - optional legacy nqc_train_1k/ .. nqc_train_100k/ and nqc_test_2k/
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

# ============================================================
# Configuration
# ============================================================
SOURCE_DIR = str(Path(__file__).resolve().parents[1] / "datasets/raw_2to5")
BASE_DEST  = str(Path(__file__).resolve().parents[1] / "datasets")
CACHE_FILE = os.path.join(BASE_DEST, ".chiNlimited_samples_cache.pkl")

TRAIN_POOL_DIR  = os.path.join(BASE_DEST, "nqc_train_pool")
TEST_POOL_DIR   = os.path.join(BASE_DEST, "nqc_test_pool")

# Target per-block-count pool sizes
N_BLOCKS_VALUES = [2, 3, 4, 5]
SAMPLES_PER_BLOCK_TEST_POOL = 5000   # 20k test pool = 4 x 5,000
SAMPLES_PER_BLOCK_TRAIN_POOL = 25000 # 100k train pool = 4 x 25,000

# Step 2: target training-subset sizes
TRAIN_TARGET_SIZES = [
    1000, 2000, 3000, 4000, 5000,
    6000, 7000, 8000, 9000, 10000,
    20000, 30000, 40000, 50000,
    60000, 70000, 80000, 90000, 100000,
]

# Step 3: final test set size (2k)
FINAL_TEST_SIZE = 2000

SEED = 42


# ============================================================
# Data structure
# ============================================================
class SampleInfo:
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


# ============================================================
# Helper functions
# ============================================================
def extract_block_count(topology: str) -> int:
    """Extract block count from a topology string, e.g., 'Random_2blocks' -> 2."""
    if 'blocks' in topology:
        parts = topology.replace('Random_', '').replace('blocks', '')
        try:
            return int(parts)
        except ValueError:
            return 0
    return 0


def extract_fA(data: dict) -> float:
    """Extract total A-block volume fraction from a parsed YAML dictionary."""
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
    """Parse a single YAML file and return (n_blocks, SampleInfo) or None."""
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
    """Scan dataset in parallel and return {n_blocks: [SampleInfo, ...]}."""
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
    """
    Uniformly stratified sampling assigning equal sample counts per block count.
    Tops up from remaining samples if any group has a deficit.
    """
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

    # Top up from remaining samples if any group is short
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
    """Uniformly stratified sampling from a pool dictionary grouped by block count."""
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
    """Copy paired .mat and .yml sample files into a flat destination directory."""
    os.makedirs(dest_dir, exist_ok=True)
    for i, sample in enumerate(samples):
        mat_src = sample.mat_path
        yml_src = sample.yml_path

        # Output filename format: {n_blocks}blocks_{orig_name}
        orig_name = Path(mat_src).stem
        new_name  = f"{sample.n_blocks}blocks_{orig_name}"
        shutil.copy2(mat_src, os.path.join(dest_dir, f"{new_name}.mat"))
        shutil.copy2(yml_src, os.path.join(dest_dir, f"{new_name}.yml"))

        if (i + 1) % 5000 == 0 or (i + 1) == len(samples):
            print(f"    Copy progress: {i + 1}/{len(samples)}")


def count_by_blocks(directory: str) -> dict:
    """Count .yml files under directory grouped by block count."""
    counts = defaultdict(int)
    for root, dirs, files in os.walk(directory):
        for f in files:
            if f.endswith('.yml'):
                # Filename format: {n}blocks_{orig_name}.yml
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
    """Print sample counts broken down by block count."""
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


# ============================================================
# Step 1: Split full dataset -> test pool (20k) + train pool (100k)
# ============================================================
def step1_split_pools(samples_by_nblocks: dict, seed: int = 42):
    """Split full dataset into test pool (20k) and train pool (100k) and write both to disk."""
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

    # Write both pools to disk
    print(f"\n  Saving test pool to {TEST_POOL_DIR}")
    copy_samples(test_pool_samples, TEST_POOL_DIR)
    copy_samples(train_pool_samples, TRAIN_POOL_DIR)

    return test_pool_samples, train_pool_samples


# ============================================================
# Step 2: Sample training subsets from the train pool
# ============================================================
def step2_sample_train_sets(train_pool_samples: list, seed: int = 42):
    """Sample balanced 1k-100k training subsets from the train pool."""
    print("\n" + "=" * 60)
    print("Step 2: Sampling Training Subsets from Train Pool (1k-100k)")
    print("=" * 60)

    # Group by block count
    train_pool_by_nb = defaultdict(list)
    for s in train_pool_samples:
        train_pool_by_nb[s.n_blocks].append(s)

    for target_size in TRAIN_TARGET_SIZES:
        dest_dir = os.path.join(BASE_DEST, f"nqc_train_{target_size // 1000}k"
                                if target_size % 1000 == 0 and target_size >= 1000
                                else f"nqc_train_{target_size}")

        # Skip if target subset is already populated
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


# ============================================================
# Step 3: Sample final 2k test set from the test pool
# ============================================================
def step3_sample_test_set(test_pool_samples: list, seed: int = 42):
    """Sample a balanced 2k test set (500 per block count) from the saved 20k test pool."""
    print("\n" + "=" * 60)
    print("Step 3: Sampling Final Test Set (2k) from Test Pool (20k)")
    print("=" * 60)

    dest_dir = os.path.join(BASE_DEST, "nqc_test_2k")

    if os.path.exists(dest_dir):
        existing = len([f for f in os.listdir(dest_dir) if f.endswith('.yml')])
        if existing >= FINAL_TEST_SIZE * 0.98:
            print(f"  [Skip] nqc_test_2k already exists ({existing} samples)")
            return

    # Rescan the saved test pool directory and group by block count
    print(f"  Rescanning test pool directory: {TEST_POOL_DIR}")
    test_pool_by_nb = defaultdict(list)

    for root, dirs, files in os.walk(TEST_POOL_DIR):
        for fname in files:
            if not fname.endswith('.yml'):
                continue
            # Filename format: {nblocks}_{orig_name}.yml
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


# ============================================================
# Main workflow
# ============================================================
def main():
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
    # Scan the requested source on each run; do not reuse a cache from another source.

    print("=" * 60)
    print("Unified Stratified Dataset Sampling")
    print(f"Source: {SOURCE_DIR} -> {BASE_DEST}")
    print("=" * 60)

    # 0. Scan source directory
    samples_by_nblocks = scan_dataset(SOURCE_DIR, n_workers=16)

    for nb in sorted(samples_by_nblocks.keys()):
        print(f"    {nb}-blocks: {len(samples_by_nblocks[nb])}")

    # Step 1
    test_pool, train_pool = step1_split_pools(samples_by_nblocks, seed=SEED)

    # Step 2
    if args.legacy_subsets:
        step2_sample_train_sets(train_pool, seed=SEED)

    # Step 3
    if args.legacy_subsets:
        step3_sample_test_set(test_pool, seed=SEED)

    # ============================================================
    # Final report
    # ============================================================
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
