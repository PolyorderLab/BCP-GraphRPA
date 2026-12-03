#!/usr/bin/env python3
"""Assemble the four-panel architecture and spinodal distribution overview figure."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT / "results/figures/architecture_distributions"
sys.path.insert(0, str(ROOT))
from src.plotting.paper_style import configure_paper_style, save_dual  # noqa: E402


def halves(path: Path):
    """Split a vertically stacked two-panel raster image into upper and lower arrays."""
    image = mpimg.imread(path)
    midpoint = image.shape[0] // 2
    return image[:midpoint], image[midpoint:]


def main() -> None:
    """Combine rendered topology and violin panels into a labeled four-panel figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    figures_dir = args.figures_dir
    configure_paper_style()
    panel_a, panel_c = halves(figures_dir / "ac_representative_topologies.png")
    panel_b = mpimg.imread(figures_dir / "panel_b_response_distribution.png")
    panel_d = mpimg.imread(figures_dir / "panel_d_response_distribution.png")
    fig, axes = plt.subplots(2, 2, figsize=(24, 16.2), facecolor="white")
    for ax, image, label in zip(axes.flat, (panel_a, panel_b, panel_c, panel_d), "abcd"):
        ax.imshow(image)
        ax.axis("off")
        ax.text(0.015, 0.985, f"({label})", transform=ax.transAxes,
                ha="left", va="top", fontsize=32, fontweight="bold", color="black")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99, wspace=0.015, hspace=0.015)
    save_dual(fig, figures_dir / "figure_acbd_four_panel", tight=False)
    plt.close(fig)


if __name__ == "__main__":
    main()
