#!/usr/bin/env python3
"""Wait for active MLP or GNN validation jobs to finish before launching the Transformer pipeline."""

import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PYTHON = Path(sys.executable)
PIPELINE = Path(__file__).resolve().parent / "run_pipeline.py"
BLOCKERS = (
    "workflows/02_model_selection/mlp/run_hyperparameter_search.py",
    "src/models/mlp_validation_worker.py",
    "workflows/02_model_selection/gnn/run_hyperparameter_search.py",
    "src/models/gnn_validation_worker.py",
)


def blocking_processes():
    """List active process IDs matching concurrent MLP or GNN hyperparameter searches."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    found = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(blocker in command for blocker in BLOCKERS):
            found.append((int(entry.name), command))
    return found


def main():
    """Poll for active GPU jobs and launch the Transformer selection pipeline once clear."""
    while True:
        blockers = blocking_processes()
        if not blockers:
            break
        summary = ", ".join(str(pid) for pid, _ in blockers)
        print(f"waiting for existing MLP/GNN GPU studies: pids={summary}", flush=True)
        time.sleep(60)
    print("GPU-study blockers cleared; launching complete Transformer pipeline", flush=True)
    subprocess.run(
        [str(PYTHON), str(PIPELINE)],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
