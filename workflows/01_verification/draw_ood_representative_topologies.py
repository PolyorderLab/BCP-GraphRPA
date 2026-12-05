#!/usr/bin/env python3
"""Select and draw individual and composite representative OOD topologies for Figure 3c."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import networkx as nx
import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.plotting.paper_style import TOPOLOGY_COLORS, configure_paper_style, save_dual  # noqa: E402

DEFAULT_OOD_DIR = ROOT / "data/architecture_distributions/architecture/ood"
DEFAULT_MANIFEST = ROOT / "data/architecture_distributions/responses/ood_6to10blocks_response_manifest.csv"
DEFAULT_OUT_DIR = ROOT / "results/figures/architecture_distributions/individual_topologies/ood"

REPRESENTATIVE_OOD_SAMPLES = [
    "6blocks_sample_00089",
    "7blocks_sample_00366",
    "8blocks_sample_00146",
    "9blocks_sample_00218",
    "10blocks_sample_00320",
]


def load_blocks(ood_dir: Path, sample_name: str) -> tuple[dict, list[dict]]:
    """Load the system dictionary and block list from an OOD YAML record."""
    with (ood_dir / f"{sample_name}.yml").open(encoding="utf-8") as handle:
        system = yaml.safe_load(handle)["system"]
    return system, system["components"][0]["blocks"]


def topology_layout(blocks: list[dict]) -> dict[str, np.ndarray]:
    """Compute a centered, principal-axis-aligned Kamada-Kawai node layout."""
    graph = nx.Graph()
    graph.add_edges_from(tuple(block["ends"]) for block in blocks)
    pos = nx.kamada_kawai_layout(graph, weight=None)
    nodes = sorted(pos)
    points = np.asarray([pos[node] for node in nodes], dtype=float)
    points -= points.mean(axis=0)
    _, _, vh = np.linalg.svd(points, full_matrices=False)
    points = points @ vh.T
    if np.ptp(points[:, 0]) < np.ptp(points[:, 1]):
        points = points[:, ::-1]
    points[:, 0] /= max(np.max(np.abs(points[:, 0])), 1e-9)
    points[:, 1] /= max(np.max(np.abs(points[:, 1])), 1e-9)
    points[:, 1] *= 0.72
    return {node: points[i] for i, node in enumerate(nodes)}


def curved_path(p0: np.ndarray, p2: np.ndarray, bend: float) -> MplPath:
    """Build a quadratic Bezier path between endpoints p0 and p2."""
    midpoint = 0.5 * (p0 + p2)
    delta = p2 - p0
    length = max(float(np.linalg.norm(delta)), 1e-9)
    normal = np.array([-delta[1], delta[0]]) / length
    control = midpoint + bend * length * normal
    return MplPath([p0, control, p2], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])


def draw_panel(
    ax,
    blocks: list[dict],
    *,
    linewidth: float = 5.8,
    panel_number: int | None = None,
    n_blocks: int | None = None,
) -> None:
    """Render curved A/B block segments for one OOD topology."""
    pos = topology_layout(blocks)
    for edge_index, block in enumerate(blocks):
        p0, p2 = (pos[node] for node in block["ends"])
        bend = 0.075 * (-1 if edge_index % 2 else 1)
        patch = PathPatch(
            curved_path(p0, p2, bend),
            fill=False,
            color=TOPOLOGY_COLORS[str(block["segment"])],
            linewidth=linewidth,
            capstyle="round",
            joinstyle="round",
            zorder=2,
        )
        ax.add_patch(patch)
    if panel_number is not None:
        ax.text(-0.055, 1.09, f"({panel_number})", transform=ax.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold", color="#222222")
    if n_blocks is not None:
        ax.text(0.5, -0.055, f"{n_blocks} blocks", transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color="#292929")
    ax.set(xlim=(-1.18, 1.18), ylim=(-0.92, 0.92), aspect="equal")
    ax.axis("off")


def main() -> None:
    """Export standalone c1-c5 topology subpanels, composite Figure 3c, and metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ood-dir", type=Path, default=DEFAULT_OOD_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    configure_paper_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.manifest).set_index("sample_name")

    canvas_w, canvas_h = 4800.0, 2820.0
    panel_w, panel_h = 1600.0, 1260.0
    content_w, content_h = 1350.0, 820.0
    top_px = 70.0
    fig = plt.figure(figsize=(8.0, 4.7), facecolor="white")
    axes = []
    for index in range(5):
        col, row = index % 3, index // 3
        cell_left = col * panel_w if row == 0 else (col + 0.5) * panel_w
        left = (cell_left + (panel_w - content_w) / 2.0) / canvas_w
        bottom_from_top = top_px + row * panel_h + 105.0
        bottom = 1.0 - (bottom_from_top + content_h) / canvas_h
        axes.append(fig.add_axes([left, bottom, content_w / canvas_w, content_h / canvas_h]))

    output_rows = []
    audit = {}
    for panel_number, (ax, sample_name) in enumerate(zip(axes, REPRESENTATIVE_OOD_SAMPLES), 1):
        row = frame.loc[sample_name]
        system, blocks = load_blocks(args.ood_dir, sample_name)
        n_blocks = int(row["block_count"])
        draw_panel(ax, blocks, linewidth=2.2, panel_number=panel_number, n_blocks=n_blocks)

        # Export standalone subpanel image matching Figure 3c stroke proportions.
        sub_fig, sub_ax = plt.subplots(figsize=(4.0, 3.0), facecolor="white")
        draw_panel(sub_ax, blocks, linewidth=5.8)
        save_dual(sub_fig, args.output_dir / f"c{panel_number}_{sample_name}", tight=True)
        plt.close(sub_fig)

        output_rows.append(
            {
                "panel": f"c{panel_number}",
                "sample_name": sample_name,
                "block_count": n_blocks,
                "shape_class": str(row["shape_class"]),
                "max_degree": int(row["max_degree"]),
                "n_branch_nodes": int(row["n_branch_nodes"]),
                "degree_sequence": str(row["degree_sequence"]),
                "chiN_star": float(system["χN_star"]),
                "k_star": float(system["k_star"]),
                "f_A": float(row["f_A"]),
                "ab_sequence": "; ".join(f'{b["label"]}={b["segment"]}' for b in blocks),
                "edge_list": "; ".join(f'{b["label"]}:{b["ends"][0]}-{b["ends"][1]}' for b in blocks),
            }
        )
        audit[str(n_blocks)] = {
            "selected_sample": sample_name,
            "max_degree": int(row["max_degree"]),
            "n_branch_nodes": int(row["n_branch_nodes"]),
            "degree_sequence": str(row["degree_sequence"]),
        }

    handles = [
        Line2D([0], [0], color=TOPOLOGY_COLORS["A"], lw=2.9, solid_capstyle="round", label="A block"),
        Line2D([0], [0], color=TOPOLOGY_COLORS["B"], lw=2.9, solid_capstyle="round", label="B block"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.018), handlelength=2.3, columnspacing=5.0, fontsize=12.0)
    out_stem = args.output_dir / "ood_representative_topologies_6to10blocks"
    save_dual(fig, out_stem, tight=False)
    fig.savefig(out_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)

    with (args.output_dir / "ood_representative_topologies_6to10blocks_samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    with (args.output_dir / "ood_representative_topologies_6to10blocks_selection.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "selection_rule": "progressive block-count and junction-functionality progression across unconstrained 6-10-block trees (d_max = 3, 3, 4, 6, 7)",
                "colors": TOPOLOGY_COLORS,
                "per_block_count": audit,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved individual Figure 3c subpanels and metadata under {args.output_dir}")


if __name__ == "__main__":
    main()
