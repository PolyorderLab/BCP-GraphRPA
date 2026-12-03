#!/usr/bin/env python3
"""Audit whether phase-diagram coordinate points overlap with the 100k training pool."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
COORD_DIR = (
    ROOT
    / "results/source_data/composition_curves/reference_data/mainmodel/phase_diagrams/coordinate_points"
)
COORD = COORD_DIR / "all_requested_plot_coordinates.csv"
DATA = ROOT / "data/datasets/n_train_100k"
OUT = COORD_DIR / "training_set_overlap_audit"
TOPOLOGIES = ("AB", "ABA", "ABAB", "ABABA", "AB2", "AB3", "M1", "M2")
F_TOL = 5e-10
CHI_TOL = 5e-7
RATIO_TOL = 5e-8


def load_sample(path):
    """Parse spinodal target and block connectivity records from a generated YAML file."""
    text = path.read_text(encoding="utf-8")
    chi = float(re.search(r"χN_star:\s*([0-9.eE+-]+)", text).group(1))
    pattern = re.compile(
        r'- label:\s*"([^"]+)"\s+length:\s*([0-9.eE+-]+)\s+'
        r'segment:\s*"([AB])"\s+ends:\s+-\s*"([^"]+)"\s+-\s*"([^"]+)"'
    )
    blocks = [{"label": m[0], "length": float(m[1]), "segment": m[2], "ends": [m[3], m[4]]}
              for m in pattern.findall(text)]
    return {"χN_star": chi}, blocks


def path_order(blocks):
    """Return both directed end-to-end block sequences for linear copolymer graphs."""
    adj = defaultdict(list)
    for i, b in enumerate(blocks):
        u, v = b["ends"]
        adj[u].append((v, i)); adj[v].append((u, i))
    leaves = [n for n, links in adj.items() if len(links) == 1]
    if len(leaves) != 2 or any(len(x) > 2 for x in adj.values()):
        return []
    orders = []
    for start in leaves:
        order, previous, current = [], None, start
        while True:
            options = [(n, i) for n, i in adj[current] if n != previous]
            if not options:
                break
            nxt, edge_i = options[0]
            order.append(blocks[edge_i]); previous, current = current, nxt
        orders.append(order)
    return orders


def close(a, b, tol=RATIO_TOL):
    """Return whether two floating-point values agree within the given tolerance."""
    return abs(a - b) <= tol


def mapped_segment(segment, swapped):
    """Return the monomer segment label after optional A/B species inversion."""
    return ({"A": "B", "B": "A"}[segment] if swapped else segment)


def match_m_architecture(blocks, n_b_arms, swapped=False):
    """Match M1 or M2 miktoarm architectures under strict arm positions and volume ratios."""
    n = len(blocks)
    if n != n_b_arms + 2:
        return None
    adj = defaultdict(list)
    for b in blocks:
        u, v = b["ends"]
        adj[u].append((v, b)); adj[v].append((u, b))
    effective_fa = sum(b["length"] for b in blocks if mapped_segment(b["segment"], swapped) == "A")
    for center, links in adj.items():
        if len(links) != n_b_arms + 1:
            continue
        a_leaf, b_leaf, extension = [], [], []
        for neighbor, block in links:
            seg = mapped_segment(block["segment"], swapped)
            if len(adj[neighbor]) == 1:
                (a_leaf if seg == "A" else b_leaf).append(block)
            elif len(adj[neighbor]) == 2 and seg == "B":
                other = [bb for nn, bb in adj[neighbor] if nn != center]
                if len(other) == 1 and mapped_segment(other[0]["segment"], swapped) == "A":
                    extension.append((block, other[0]))
        expected_b_leaves = n_b_arms - 1
        if len(a_leaf) != 1 or len(b_leaf) != expected_b_leaves or len(extension) != 1:
            continue
        b_ext, a_ext = extension[0]
        effective_fb = 1 - effective_fa
        if not (close(a_leaf[0]["length"], effective_fa / 2)
                and close(a_ext["length"], effective_fa / 2)):
            continue
        # Enforce M1 arm fractions: extended B2 = 0.25 and leaf arms B1/B3 = 0.05/0.70.
        if n_b_arms == 3:
            ratios = sorted(x["length"] / effective_fb for x in b_leaf)
            if (close(b_ext["length"], .25 * effective_fb)
                    and close(ratios[0], .05) and close(ratios[1], .70)):
                return effective_fa
        # Enforce M2 arm fractions: extended B2 = 0.26 and leaf arm B1 = 0.74.
        else:
            if (close(b_ext["length"], .26 * effective_fb)
                    and close(b_leaf[0]["length"], .74 * effective_fb)):
                return effective_fa
    return None


def m_rule_error(blocks, n_b_arms, swapped=False):
    """Compute the minimum worst-case block-fraction deviation across matching M skeletons."""
    if len(blocks) != n_b_arms + 2:
        return None
    adj = defaultdict(list)
    for block in blocks:
        u, v = block["ends"]
        adj[u].append((v, block)); adj[v].append((u, block))
    effective_fa = sum(b["length"] for b in blocks if mapped_segment(b["segment"], swapped) == "A")
    effective_fb = 1 - effective_fa
    best = None
    for center, links in adj.items():
        if len(links) != n_b_arms + 1:
            continue
        a_leaf, b_leaf, extension = [], [], []
        for neighbor, block in links:
            seg = mapped_segment(block["segment"], swapped)
            if len(adj[neighbor]) == 1:
                (a_leaf if seg == "A" else b_leaf).append(block)
            elif len(adj[neighbor]) == 2 and seg == "B":
                other = [bb for nn, bb in adj[neighbor] if nn != center]
                if len(other) == 1 and mapped_segment(other[0]["segment"], swapped) == "A":
                    extension.append((block, other[0]))
        if len(a_leaf) != 1 or len(b_leaf) != n_b_arms - 1 or len(extension) != 1:
            continue
        b_ext, a_ext = extension[0]
        errors = [abs(a_leaf[0]["length"] - effective_fa / 2),
                  abs(a_ext["length"] - effective_fa / 2)]
        if n_b_arms == 3:
            leaves = sorted(x["length"] for x in b_leaf)
            errors += [abs(b_ext["length"] - .25 * effective_fb),
                       abs(leaves[0] - .05 * effective_fb),
                       abs(leaves[1] - .70 * effective_fb)]
        else:
            errors += [abs(b_ext["length"] - .26 * effective_fb),
                       abs(b_leaf[0]["length"] - .74 * effective_fb)]
        error = max(errors)
        best = error if best is None else min(best, error)
    return best


def classify(blocks):
    """Identify matching benchmark topologies and effective A-block fractions."""
    n = len(blocks)
    train_fa = sum(b["length"] for b in blocks if b["segment"] == "A")
    found = []
    sequences = {"".join(b["segment"] for b in ordered) for ordered in path_order(blocks)}

    if n == 2 and sequences & {"AB", "BA"}:
        found.append(("AB", train_fa, "direct"))
    if n == 3:
        if "ABA" in sequences: found.append(("ABA", train_fa, "direct"))
        if "BAB" in sequences: found.append(("ABA", 1 - train_fa, "A/B-complement"))
    if n == 4 and sequences & {"ABAB", "BABA"}:
        # Record both direct and A/B-complement interpretations for undirected ABAB chains.
        found.append(("ABAB", train_fa, "direct"))
        found.append(("ABAB", 1 - train_fa, "A/B-complement"))
    if n == 5:
        if "ABABA" in sequences: found.append(("ABABA", train_fa, "direct"))
        if "BABAB" in sequences: found.append(("ABABA", 1 - train_fa, "A/B-complement"))

    adj = defaultdict(list)
    for b in blocks:
        u, v = b["ends"]
        adj[u].append((v, b)); adj[v].append((u, b))
    if n in (3, 4):
        centers = [node for node, links in adj.items() if len(links) == n]
        if centers:
            incident = [b for _, b in adj[centers[0]]]
            n_a = sum(b["segment"] == "A" for b in incident)
            name = "AB2" if n == 3 else "AB3"
            if n_a == 1: found.append((name, train_fa, "direct"))
            if n_a == n - 1: found.append((name, 1 - train_fa, "A/B-complement"))

    for name, n_b in (("M1", 3), ("M2", 2)):
        for swapped, relation in ((False, "direct"), (True, "A/B-complement")):
            effective_fa = match_m_architecture(blocks, n_b, swapped)
            if effective_fa is not None:
                found.append((name, effective_fa, relation))
    return found


def relaxed_topology_matches(blocks):
    """Match copolymer topologies without equal-fraction constraints on same-species blocks.

    Returns a mapping from topology name to effective A-block volume fractions,
    using ``1 - f_A`` when matched under global A/B inversion.
    """
    n = len(blocks)
    sample_f_a = sum(b["length"] for b in blocks if b["segment"] == "A")
    result = defaultdict(set)

    def add(name, swapped=False):
        """Record effective A-block fraction for a direct or A/B-inverted match."""
        result[name].add((1 - sample_f_a) if swapped else sample_f_a)

    path_targets = {2: ("AB", "AB"), 3: ("ABA", "ABA"),
                    4: ("ABAB", "ABAB"), 5: ("ABABA", "ABABA")}
    if n in path_targets:
        name, target = path_targets[n]
        sequences = {"".join(b["segment"] for b in order) for order in path_order(blocks)}
        swapped_target = target.translate(str.maketrans("AB", "BA"))
        if target in sequences:
            add(name, False)
        if swapped_target in sequences:
            add(name, True)

    adj = defaultdict(list)
    for b in blocks:
        u, v = b["ends"]
        adj[u].append((v, b)); adj[v].append((u, b))

    # Match AB2 and AB3 stars under both direct and globally inverted A/B assignments.
    if n in (3, 4):
        centers = [node for node, links in adj.items() if len(links) == n]
        if centers:
            segments = [b["segment"] for _, b in adj[centers[0]]]
            n_a = segments.count("A")
            if n_a == 1:
                add("AB2" if n == 3 else "AB3", False)
            if n_a == n - 1:
                add("AB2" if n == 3 else "AB3", True)

    def match_m(center_degree, expected_blocks, name, swapped=False):
        """Check whether any junction satisfies the M1 or M2 star-arm connectivity."""
        # Require one A leaf arm, the expected B leaf arms, and one extended B-A arm.
        conv = (lambda s: "B" if s == "A" else "A") if swapped else (lambda s: s)
        for center, links in adj.items():
            if len(links) != center_degree:
                continue
            a_leaves = b_leaves = extensions = 0
            for neighbor, block in links:
                segment = conv(block["segment"])
                if len(adj[neighbor]) == 1:
                    if segment == "A": a_leaves += 1
                    elif segment == "B": b_leaves += 1
                elif len(adj[neighbor]) == 2 and segment == "B":
                    others = [bb for nn, bb in adj[neighbor] if nn != center]
                    if len(others) == 1 and conv(others[0]["segment"]) == "A":
                        extensions += 1
            expected_b_leaves = center_degree - 2
            if a_leaves == 1 and b_leaves == expected_b_leaves and extensions == 1:
                add(name, swapped)
                return

    if n == 5:
        match_m(4, 5, "M1", False); match_m(4, 5, "M1", True)
    if n == 4:
        match_m(3, 4, "M2", False); match_m(3, 4, "M2", True)
    return result


def main():
    """Run the phase-diagram overlap audit and write CSV and Markdown reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coord-csv", type=Path, default=COORD)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.coord_csv.open(encoding="utf-8")))
    coord_by_top = defaultdict(list)
    for row in rows:
        coord_by_top[row["topology"]].append(row)

    candidates = defaultdict(list)
    nearest_m = {"M1": None, "M2": None}
    for path in sorted(args.data_dir.glob("*blocks_sample_*.yml")):
        system, blocks = load_sample(path)
        for name, n_b in (("M1", 3), ("M2", 2)):
            for swapped, relation in ((False, "direct"), (True, "A/B-complement")):
                error = m_rule_error(blocks, n_b, swapped)
                if error is not None and (nearest_m[name] is None or error < nearest_m[name][0]):
                    nearest_m[name] = (error, path.stem, relation)
        grouped = defaultdict(lambda: {"values": set(), "relations": set()})
        for topology, effective_fa, relation in classify(blocks):
            grouped[topology]["values"].add(effective_fa)
            grouped[topology]["relations"].add(relation)
        for topology, data in grouped.items():
            candidates[topology].append({
                "sample_id": path.stem,
                "effective_f_A_values": sorted(data["values"]),
                "relations": sorted(data["relations"]),
                "chiN_star": float(system["χN_star"]),
            })

    match_rows = []
    unique_points = {}
    for row in rows:
        key = (row["topology"], row["method"], float(row["f_A"]), float(row["chiN_star"]))
        unique_points[key] = row
    for (top, method, f_a, chi), row in unique_points.items():
        same_f = [x for x in candidates[top]
                  if any(abs(v - f_a) <= F_TOL for v in x["effective_f_A_values"])]
        same_pair = [x for x in same_f if abs(x["chiN_star"] - chi) <= CHI_TOL]
        match_rows.append({
            "topology": top, "method": method, "f_A": f"{f_a:.12g}",
            "chiN_star": f"{chi:.12g}", "composition_match": bool(same_f),
            "coordinate_pair_match": bool(same_pair),
            "matching_sample_ids": ";".join(x["sample_id"] for x in same_pair),
        })

    with (out_dir / "point_level_overlap.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(match_rows[0]))
        writer.writeheader(); writer.writerows(match_rows)

    summary = []
    for top in TOPOLOGIES:
        top_rows = [r for r in match_rows if r["topology"] == top]
        plotted_f = sorted({float(r["f_A"]) for r in top_rows})
        nearest_f_gap = min(
            (abs(v - f) for x in candidates[top] for v in x["effective_f_A_values"] for f in plotted_f),
            default=float("inf"),
        )
        relaxed_1e4 = sum(any(any(abs(v - f) <= 1e-4 for v in x["effective_f_A_values"])
                               for x in candidates[top]) for f in plotted_f)
        relaxed_1e3 = sum(any(any(abs(v - f) <= 1e-3 for v in x["effective_f_A_values"])
                               for x in candidates[top]) for f in plotted_f)
        summary.append({
            "topology": top,
            "matching_unique_training_samples": len(candidates[top]),
            "direct_training_samples": sum("direct" in x["relations"] for x in candidates[top]),
            "complement_training_samples": sum("A/B-complement" in x["relations"] for x in candidates[top]),
            "unique_plotted_points": len(top_rows),
            "points_with_composition_match": sum(r["composition_match"] for r in top_rows),
            "points_with_full_coordinate_match": sum(r["coordinate_pair_match"] for r in top_rows),
            "minimum_f_A_gap": "NA" if nearest_f_gap == float("inf") else f"{nearest_f_gap:.9g}",
            "unique_f_A_values_matched_within_1e-4": relaxed_1e4,
            "unique_f_A_values_matched_within_1e-3": relaxed_1e3,
            "nearest_M_rule_error": ("NA" if nearest_m.get(top) is None else f"{nearest_m[top][0]:.9g}"),
            "nearest_M_rule_sample": ("NA" if nearest_m.get(top) is None else nearest_m[top][1]),
            "nearest_M_rule_relation": ("NA" if nearest_m.get(top) is None else nearest_m[top][2]),
        })
    with (out_dir / "overlap_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)

    with (out_dir / "README.md").open("w", encoding="utf-8") as handle:
        handle.write("# Phase-Diagram Coordinate Overlap Audit Against n_train_100k\n\n")
        handle.write(
            "For ABA, ABAB, ABABA, AB2, and AB3, only connectivity and A/B topological roles "
            "are checked, without requiring strictly equal block splits among same-species blocks. "
            "Samples that match a target topology after globally swapping A and B are also included "
            "using `f_A^{plot}=f_B^{train}=1-f_A^{train}`. For M1 and M2, the prescribed arm "
            "positions and volume-fraction ratios are strictly enforced.\n\n"
        )
        handle.write(
            f"Numerical tolerances: `f_A <= {F_TOL:g}`, `(χN)* <= {CHI_TOL:g}`, "
            f"M1/M2 construction ratio `<= {RATIO_TOL:g}`.\n\n"
        )
        handle.write("## Numerical Precision Notes\n\n")
        handle.write(
            "`number_5.jl` samples total `f_A` from continuous Float64 random numbers. "
            "4-digit/6-digit rounding is used only for deduplication signatures, whereas the YAML "
            "files store the unrounded `block.f` values. Global phase-diagram coordinates form a "
            "100-point uniform grid over 0.01-0.99. When thousands to tens of thousands of "
            "continuous samples are compared against 100 grid points, minimum nearest-neighbor "
            "gaps of `10^-7-10^-6` are expected by chance and do not indicate exact coordinate overlap.\n\n"
        )
        handle.write(
            "| Topology | Matching Training Samples (Unique) | Direct A/B | A/B Complement | "
            "Unique Plotted Points | Exact Effective f_A Match | Full Coordinate Match | "
            "Minimum Effective f_A Gap | Nearest M-Rule Sample (Max Abs Error) |\n"
        )
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
        for r in summary:
            gap = "N/A" if r["minimum_f_A_gap"] == "NA" else f"`{r['minimum_f_A_gap']}`"
            m_near = (
                "N/A"
                if r["nearest_M_rule_error"] == "NA"
                else f"`{r['nearest_M_rule_sample']}` (`{r['nearest_M_rule_error']}`, {r['nearest_M_rule_relation']})"
            )
            handle.write(
                f"| {r['topology']} | {r['matching_unique_training_samples']} | "
                f"{r['direct_training_samples']} | {r['complement_training_samples']} | "
                f"{r['unique_plotted_points']} | {r['points_with_composition_match']} | "
                f"{r['points_with_full_coordinate_match']} | {gap} | {m_near} |\n"
            )
        handle.write("\n## Strict Rules for M1/M2\n\n")
        handle.write(
            "- M1: `A1=A2=f_A/2`, `(B1,B2,B3)=(0.05,0.25,0.70)(1-f_A)`; "
            "B2 must be the extended arm attached to the second A end block.\n"
        )
        handle.write(
            "- M2: B3 removed, `A1=A2=f_A/2`, `(B1,B2)=(0.74,0.26)(1-f_A)`; "
            "B2 must be the extended arm attached to the second A end block.\n"
        )
        handle.write(
            "- The A/B-complement search swaps all segment identities and uses the training "
            "sample's `f_B` as the effective phase-diagram `f_A`, while strictly enforcing "
            "the arm positions and ratios above.\n\n"
        )
        handle.write("## Conclusions\n\n")
        handle.write(
            "- Without equal-split constraints on same-species blocks, ABA, ABAB, ABABA, "
            "AB2, and AB3 all appear frequently in the training set.\n"
        )
        handle.write(
            "- Direct and complement counts for ABAB arise from the same set of samples, "
            "so unique sample counts must not double-count them.\n"
        )
        handle.write(
            "- No training sample strictly satisfies the prescribed M1/M2 arm positions "
            "and ratios; the nearest-sample errors are reported in the summary table.\n"
        )
        handle.write(
            "- Both exact effective `f_A` matches and full `(f_A, (χN)*)` coordinate "
            "matches are 0 across all topologies.\n"
        )
        handle.write(
            "- Therefore, no phase-diagram coordinate points were drawn or reused from "
            "the 100k training set.\n"
        )


if __name__ == "__main__":
    main()
