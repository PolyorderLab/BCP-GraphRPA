#!/usr/bin/env python3
"""Draw individual and composite representative in-domain topologies for Figure 3a."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.plotting.paper_style import TOPOLOGY_COLORS, configure_paper_style, draw_topology, save_dual  # noqa: E402


TRAIN_DIR = ROOT / "data/architecture_distributions/architecture/train"
OUT_DIR = ROOT / "results/figures/architecture_distributions/individual_topologies/train"

SAMPLES = [
    ("3blocks_sample_27020", "Linear, 3 blocks", "linear"),
    ("3blocks_sample_01839", "Single-junction branched, 3 blocks", "single-junction branched"),
    ("4blocks_sample_19583", "T-shaped, 4 blocks", "T-shaped branched"),
    ("5blocks_sample_12582", "Multi-junction/comb-like, 5 blocks", "multi-junction/comb-like"),
    ("5blocks_sample_00369", "Linear, 5 blocks", "linear"),
    ("5blocks_sample_04529", "Four-arm branched, 5 blocks", "four-arm star"),
]


def load_sample(data_dir: Path, stem: str) -> tuple[dict, list[dict]]:
    """Load the system dictionary and block list from a sample YAML file."""
    with (data_dir / f"{stem}.yml").open(encoding="utf-8") as handle:
        system = yaml.safe_load(handle)["system"]
    return system, system["components"][0]["blocks"]


def render_chain_axis(ax, blocks: list[dict], positions: dict[str, tuple[float, float]]) -> None:
    """Draw curved A/B block paths without vertex scatter markers on one axis."""
    edges = [(*block["ends"], str(block["segment"]), 0.16) for block in blocks]
    collection_start = len(ax.collections)
    patch_start = len(ax.patches)
    draw_topology(ax, positions, edges)
    for patch in ax.patches[patch_start:]:
        patch.set_linewidth(5.8)
    for collection in list(ax.collections[collection_start:]):
        collection.remove()
    ax.set(xlim=(-1.18, 1.18), ylim=(-0.88, 0.88), aspect="equal")
    ax.axis("off")


def main() -> None:
    """Export standalone per-topology schematics, composite 2x3 panel, and sample metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    # Import layout helper via importlib because parent directory starts with a digit.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "redraw_ac_topologies_mpltex",
        Path(__file__).with_name("redraw_ac_topologies_mpltex.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    configure_paper_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.6), facecolor="white")
    table_rows = []

    for panel_no, (ax, (stem, caption, topology)) in enumerate(zip(axes.flat, SAMPLES), 1):
        system, blocks = load_sample(args.data_dir, stem)
        pos = mod.reference_a_layout(blocks)
        render_chain_axis(ax, blocks, pos)

        # Export standalone subpanel image for individual reuse.
        sub_fig, sub_ax = plt.subplots(figsize=(4.0, 3.0), facecolor="white")
        render_chain_axis(sub_ax, blocks, pos)
        save_dual(sub_fig, args.output_dir / f"a{panel_no}_{stem}", tight=True)
        plt.close(sub_fig)

        table_rows.append(
            {
                "panel": f"a{panel_no}",
                "sample_id": stem,
                "n_blocks": len(blocks),
                "topology_description": topology,
                "caption": caption,
                "edge_list": "; ".join(f"{b['label']}:{b['ends'][0]}-{b['ends'][1]}" for b in blocks),
                "ab_identities": "; ".join(f"{b['label']}={b['segment']}" for b in blocks),
                "block_volume_fractions": "; ".join(f"{b['label']}={float(b['length']):.6f}" for b in blocks),
                "chiN_star": f"{float(system['χN_star']):.7g}",
                "k_star": f"{float(system['k_star']):.7g}",
            }
        )

    handles = [
        Line2D([0], [0], color=TOPOLOGY_COLORS["A"], lw=5.8, solid_capstyle="round", label="A block"),
        Line2D([0], [0], color=TOPOLOGY_COLORS["B"], lw=5.8, solid_capstyle="round", label="B block"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.01), fontsize=20)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.12, wspace=0.05, hspace=0.10)
    save_dual(fig, args.output_dir / "figure3a_representative_topologies", tight=False)
    plt.close(fig)

    fields = list(table_rows[0])
    with (args.output_dir / "figure3a_sample_information.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table_rows)
    print(f"Saved individual Figure 3a subpanels and metadata under {args.output_dir}")


if __name__ == "__main__":
    main()
