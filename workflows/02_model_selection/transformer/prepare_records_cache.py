#!/usr/bin/env python3
"""Parse and serialize the 100k polymer YAML corpus into a binary cache."""

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("TRANSFORMER_DATA_DIR", str(ROOT / "data/datasets/n_train_100k")))
OUTPUT = Path(
    os.environ.get(
        "TRANSFORMER_RECORDS_CACHE",
        str(ROOT / "results/cache/transformer_n_train_100k_records.pkl"),
    )
)
MODEL_DIR = ROOT / "workflows/02_model_selection/transformer/dependencies_handoff/models"
sys.path.insert(0, str(MODEL_DIR))

from baseline_common import load_yml_records  # noqa: E402


def names_sha256(records):
    """Compute the SHA-256 digest of ordered record base names."""
    return hashlib.sha256(
        "\n".join(record["base_name"] for record in records).encode("utf-8")
    ).hexdigest()


def main():
    """Load 100k polymer YAML records and write the serialized cache and metadata."""
    records = load_yml_records(DATA_DIR, "chiN")
    if len(records) != 100000:
        raise RuntimeError(f"Expected 100000 records, found {len(records)}")
    payload = {
        "data_directory": str(DATA_DIR.resolve()),
        "record_count": len(records),
        "listing_sha256": names_sha256(records),
        "records": records,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(OUTPUT)
    metadata = {key: value for key, value in payload.items() if key != "records"}
    OUTPUT.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
