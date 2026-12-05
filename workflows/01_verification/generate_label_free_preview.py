#!/usr/bin/env python3
"""Generate individual label-free topology PNG previews from copolymer YAML records."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw
import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = ROOT / "data/architecture_distributions/architecture/train"
DEFAULT_OUTPUT_DIR = ROOT / "results/figures/architecture_distributions/individual_topologies/preview"

SEGMENT_COLORS = {
    "A": (2, 62, 255),
    "B": (255, 115, 0),
}
NODE_COLOR = (160, 82, 20)
BACKGROUND = (255, 255, 255)


def load_record(path: Path) -> tuple[list[dict], str]:
    """Load the block specification list and topology label from a sample YAML file."""
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    system = data["system"]
    blocks = system["components"][0]["blocks"]
    topology = str(system.get("topology", "Random"))
    return blocks, topology


def build_graph(blocks: list[dict]) -> dict[str, list[tuple[str, int]]]:
    """Build an adjacency list mapping each vertex name to (neighbor, block_index) pairs."""
    adjacency: dict[str, list[tuple[str, int]]] = {}
    for idx, block in enumerate(blocks):
        n1, n2 = block["ends"]
        adjacency.setdefault(n1, []).append((n2, idx))
        adjacency.setdefault(n2, []).append((n1, idx))
    return adjacency


def choose_root(adjacency: dict[str, list[tuple[str, int]]]) -> str:
    """Select the highest-degree node (tie-broken lexicographically) as the radial root."""
    return max(sorted(adjacency), key=lambda node: len(adjacency[node]))


def assign_layout(adjacency: dict[str, list[tuple[str, int]]]) -> dict[str, tuple[float, float]]:
    """Compute a deterministic radial tree layout rooted at the highest-degree junction."""
    root = choose_root(adjacency)
    positions: dict[str, tuple[float, float]] = {root: (0.0, 0.0)}

    def walk(node: str, parent: str | None, start_angle: float, end_angle: float, depth: int) -> None:
        children = [n for n, _ in adjacency[node] if n != parent]
        if not children:
            return
        if len(children) == 1:
            angles = [(start_angle + end_angle) / 2.0]
        else:
            step = (end_angle - start_angle) / max(1, len(children) - 1)
            angles = [start_angle + i * step for i in range(len(children))]
        radius = 1.05 + 0.18 * depth
        x0, y0 = positions[node]
        for child, angle in zip(sorted(children), angles):
            positions[child] = (x0 + radius * math.cos(angle), y0 + radius * math.sin(angle))
            spread = max(math.pi / 5.0, (end_angle - start_angle) / max(2.4, len(children) + 1.0))
            walk(child, node, angle - spread, angle + spread, depth + 1)

    degree = len(adjacency[root])
    initial_angles = [0.0] if degree <= 1 else [2.0 * math.pi * i / degree for i in range(degree)]
    for (neighbor, _), angle in zip(sorted(adjacency[root]), initial_angles):
        positions[neighbor] = (math.cos(angle), math.sin(angle))
        walk(neighbor, root, angle - math.pi / 4.0, angle + math.pi / 4.0, 1)
    return positions


def scale_positions(
    positions: dict[str, tuple[float, float]],
    width: int,
    height: int,
    margin: int,
) -> dict[str, tuple[float, float]]:
    """Scale and center layout coordinates onto a target pixel canvas."""
    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    scale = min((width - 2 * margin) / span_x, (height - 2 * margin) / span_y)
    offset_x = (width - scale * span_x) / 2.0
    offset_y = (height - scale * span_y) / 2.0
    return {
        node: (offset_x + (x - min_x) * scale, offset_y + (y - min_y) * scale)
        for node, (x, y) in positions.items()
    }


def quad_point(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    """Evaluate a quadratic Bezier curve at parameter t in [0, 1]."""
    u = 1.0 - t
    return (
        u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
        u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
    )


def curved_edge_points(
    p0: tuple[float, float],
    p2: tuple[float, float],
    curve: float = 0.16,
    steps: int = 80,
) -> list[tuple[float, float]]:
    """Discretize a gently curved block segment between endpoints p0 and p2."""
    mx = (p0[0] + p2[0]) / 2.0
    my = (p0[1] + p2[1]) / 2.0
    dx = p2[0] - p0[0]
    dy = p2[1] - p0[1]
    length = max(math.hypot(dx, dy), 1e-6)
    normal = (-dy / length, dx / length)
    p1 = (mx + normal[0] * length * curve, my + normal[1] * length * curve)
    return [quad_point(p0, p1, p2, i / steps) for i in range(steps + 1)]


def draw_record(
    blocks: list[dict],
    out_path: Path,
    width: int = 1728,
    height: int = 972,
    show_junction_nodes: bool = False,
    show_leaf_nodes: bool = False,
) -> None:
    """Render one copolymer chain as a supersampled antialiased PNG."""
    scale = 2
    canvas = Image.new("RGB", (width * scale, height * scale), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    adjacency = build_graph(blocks)
    positions = scale_positions(assign_layout(adjacency), width * scale, height * scale, margin=80 * scale)
    edge_width = 5 * scale
    node_radius = 8 * scale

    for block in blocks:
        n1, n2 = block["ends"]
        segment = str(block["segment"])
        color = SEGMENT_COLORS.get(segment, (80, 80, 80))
        points = curved_edge_points(positions[n1], positions[n2])
        draw.line(points, fill=color, width=edge_width, joint="curve")

    if show_junction_nodes:
        for node, (x, y) in positions.items():
            if not show_leaf_nodes and len(adjacency[node]) == 1:
                continue
            draw.ellipse((x - node_radius, y - node_radius, x + node_radius, y + node_radius), fill=NODE_COLOR)

    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    canvas = canvas.resize((width, height), resample)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    """Parse CLI options and export individual label-free topology PNG previews."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--show-junctions", action="store_true")
    args = parser.parse_args()

    yml_files = sorted(args.input_dir.glob("*.yml"))[: args.limit]
    if not yml_files:
        raise SystemExit(f"No .yml files found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(yml_files, 1):
        blocks, topology = load_record(path)
        out_path = args.output_dir / f"{path.stem}_{topology}.png"
        draw_record(blocks, out_path, show_junction_nodes=args.show_junctions)
        print(f"[{i}/{len(yml_files)}] {out_path}")

    print(f"Done: {args.output_dir}")


if __name__ == "__main__":
    main()
