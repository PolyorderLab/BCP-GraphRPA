#!/usr/bin/env python3
"""Audit invariance of strict PolymerType sequence canonicalization under graph relabeling."""

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "workflows/02_model_selection/transformer/dependencies_handoff/models"
sys.path.insert(0, str(MODEL_DIR))

from baseline_common import load_yml_records
from train_transformer_polymer_type import polymer_type_sequence_from_record


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def adversarial_rename(record):
    """Permute block ordering, reverse block endpoints, and relabel identifiers."""
    transformed = copy.deepcopy(record)
    blocks = transformed["system"]["components"][0]["blocks"]
    endpoints = sorted({endpoint for block in blocks for endpoint in block["ends"]})
    mapping = {
        endpoint: f"renamed_endpoint_{1009 + 37 * i}"
        for i, endpoint in enumerate(reversed(endpoints))
    }
    for i, block in enumerate(blocks):
        block["label"] = f"unrelated_block_label_{len(blocks) - i}"
        block["ends"] = [mapping[block["ends"][1]], mapping[block["ends"][0]]]
    digest = hashlib.sha256(record["base_name"].encode("utf-8")).hexdigest()
    random.Random(int(digest[:16], 16)).shuffle(blocks)
    return transformed


def main():
    """Verify strict canonicalization invariance across training and test records."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    records = load_yml_records(args.train_dir) + load_yml_records(args.test_dir)
    representations = ["species_fraction_only", "no_shared_junction", "full_topology"]
    failures = []
    checked = 0
    for record in records:
        transformed = adversarial_rename(record)
        for representation in representations:
            expected = polymer_type_sequence_from_record(
                record, representation=representation, canonicalization="strict"
            )
            actual = polymer_type_sequence_from_record(
                transformed, representation=representation, canonicalization="strict"
            )
            checked += 1
            if expected != actual:
                failures.append(
                    {"base_name": record["base_name"], "representation": representation}
                )
                if len(failures) >= 20:
                    break
        if len(failures) >= 20:
            break
    result = {
        "train_dir": str(Path(args.train_dir).resolve()),
        "test_dir": str(Path(args.test_dir).resolve()),
        "record_count": len(records),
        "representations": representations,
        "comparisons_checked": checked,
        "failure_count": len(failures),
        "failures": failures,
        "serializer_sha256": file_sha256(MODEL_DIR / "train_transformer_polymer_type.py"),
        "transformations": [
            "rename all endpoint identifiers",
            "rename all block labels",
            "reverse each block end pair",
            "shuffle the input block list",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
