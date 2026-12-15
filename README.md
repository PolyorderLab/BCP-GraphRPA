# BCP-GraphRPA

**Effective Graph Neural Representation of Chain Architectures of Block Copolymers**

This repository is the reproducibility package accompanying the manuscript *Effective Graph Neural Representation of Chain Architectures of Block Copolymers* ([arXiv:2610.20374](https://doi.org/10.48550/arXiv.2610.20374)), publicly available at [https://github.com/PolyorderLab/BCP-GraphRPA](https://github.com/PolyorderLab/BCP-GraphRPA). The framework encodes arbitrary linear and branched AB block-copolymer architectures as junction–block graphs (junction nodes with degree and endpoint features; block edges with chemistry and volume-fraction attributes) processed by a five-layer GINE encoder to predict random-phase-approximation (RPA) linear stability limits—specifically the critical Flory–Huggins interaction strength $(\chi N)^*$ and the corresponding instability wavevector $k^*$. All shared Python modules, fixed splits, pretrained five-seed checkpoints, standalone Julia RPA code, bundled source data, and plotting notebooks needed to verify the pipeline and regenerate all manuscript and Supplementary Information figures are included.

<p align="center">
  <img src="results/figures/schematics/figure1_architecture_representation.png" alt="Figure 1: BCP-GraphRPA junction-block graph representation and workflow" width="100%">
</p>
<p align="center">
  <em>Figure 1 | Junction–block graph representation of block-copolymer chain architectures and evaluation workflow for RPA instability-limit prediction, block-count extrapolation, mechanistic alignment, and cross-target transfer.</em>
</p>

## Repository Structure

```text
.
├── src/                        # Shared graph builders, data loaders, label utilities, model workers, plotting styles
├── data/
│   ├── example/n_train_1k/     # 1,000 paired MAT/YML records for local verification
│   ├── splits/                 # Fixed 80k/20k split, nested subsets, release manifests, and split builders
│   ├── architecture_distributions/  # Architecture-space and response distributions for Fig. 3
│   ├── interpretability/       # RPA edge decompositions, layer probes, and counterfactual datasets for Fig. 6
│   ├── schematics/             # Schematic image assets for Fig. 1
│   └── generation/             # Julia architecture generators and standalone RPA solver (data/generation/rpa/)
├── checkpoints/                # Frozen 5-seed checkpoints (seed202601–seed202605) for GNN, MLP, and Transformer
├── workflows/
│   ├── 01_verification/        # End-to-end bundle verification and response-data export
│   ├── 02_model_selection/     # Hyperparameter screening, ablations, nested scaling, supplementary confirmation
│   ├── 03_benchmark_evaluation/# Independent seed-43 in-domain and 6–10-block extrapolation inference
│   ├── 04_interpretability/    # RPA edge decomposition, layerwise probes, and block-placement counterfactuals
│   ├── 05_kstar_transfer/      # Cross-target k* transfer learning and frozen-embedding MLP probes
│   └── 06_composition_curves/  # Multi-seed stability-limit curves across composition and literature architectures
├── notebooks/                  # Jupyter notebooks regenerating main Figs. 1–9 and SI Figs. S1–S23
├── results/
│   ├── source_data/            # Bundled numerical CSV/JSON/NPZ inputs read by the plotting notebooks
│   ├── tables/                 # Machine-readable table sources and protocol manifests
│   └── figures/                # Reference PNG/SVG/PDF figures and editable schematics
├── environment.yml             # Conda environment specification (Python 3.12.10)
├── requirements.txt            # Pinned Python package requirements
└── LICENSE                     # Apache License 2.0
```

## Quickstart (5-Minute Local Verification)

Run all commands from the repository root. On Windows, enable long paths when cloning:

```sh
git clone -c core.longpaths=true https://github.com/PolyorderLab/BCP-GraphRPA.git
cd BCP-GraphRPA
```

### 1. Environment Setup

Using Conda (recommended):

```bash
conda env create -f environment.yml
conda activate tapd
python -m ipykernel install --user --name tapd --display-name TAPD
```

Or using a Python 3.12 virtual environment:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Figure notebooks and all verification checks below run on CPU. Full training and large-scale inference workflows benefit from a CUDA-capable GPU (the reference environment uses PyTorch 2.12.0).

### 2. Local Verification Commands

Run these six checks to verify the data pipeline, label conversion, canonical sequence serialization invariance, pretrained GNN checkpoint, counterfactual summary, and standalone Julia RPA solver:

```bash
# 1. Verify MAT/YML pairing, split logic, exclusions, and target parsing on bundled examples
python data/check_data_pipeline.py

# 2. Verify wavelength (L*/Rg) to wavevector (k*Rg) label conversion
python src/check_label_conversion.py

# 3. Verify canonical polymer-type sequence serialization invariance (<1 s unit test)
python -m unittest workflows/02_model_selection/transformer/test_transformer_polymer_type_canonicalization.py

# 4. Load a frozen GNN checkpoint and run a CPU forward/training smoke test on bundled data
python workflows/01_verification/verify_bundle.py --data-dir data/example/n_train_1k --device cpu

# 5. Summarize matched block-placement counterfactual results from bundled outputs
python workflows/04_interpretability/run_block_placement_counterfactual.py --summarize-only

# 6. Run the standalone Julia RPA stability-limit smoke test (Julia 1.12.7)
julia --project=data/generation/rpa data/generation/rpa/smoke_test.jl
```

> **Standalone RPA solver (`data/generation/rpa/`):** The RPA stability-limit solver in `data/generation/rpa/ExtractedPolyorderRPA.jl` is a self-contained module extracted from our in-house `Polyorder.jl` package (Apache-2.0) and operates alongside the open-source `Polymer.jl` and `PolymerArchitecture.jl` packages. Before the first Julia run, instantiate the project environment if needed: `julia --project=data/generation/rpa -e "using Pkg; Pkg.instantiate()"`.

### 3. Regenerate Figures

Launch Jupyter from the repository root and execute `notebooks/main_figures.ipynb` or `notebooks/si_figures.ipynb`:

```bash
python -m notebook notebooks/
```

All data panels are plotted directly from bundled numerical files under `data/` and `results/source_data/` without retraining. Outputs are written to `results/reproduced/`. See [`notebooks/README.md`](notebooks/README.md) for the full figure-to-input table.

## Paper-to-Code Quick Map

| Manuscript Item | Plotting Notebook | Core Code / Workflow | Bundled Data / Source Data |
| --- | --- | --- | --- |
| **Fig. 1** (Chain architecture & graph representation) | `notebooks/main_figures.ipynb` (Fig. 1) | `src/ira_graph_common.py` | `results/figures/schematics/figure1_architecture_representation.png`, `results/GINE_concise_editable.pptx` |
| **Fig. 2** (GINE encoder schematic) | `notebooks/main_figures.ipynb` (Fig. 2) | `src/models/gnn_validation_worker.py` | `results/figures/schematics/figure9_gine_encoder.png`, `results/GINE_concise_editable.pptx` |
| **Fig. 3** (Architecture & response distributions) | `notebooks/main_figures.ipynb` (Fig. 3) | `workflows/01_verification/export_response_data.py` | `data/architecture_distributions/` |
| **Fig. 4** (Independent test-set comparison) | `notebooks/main_figures.ipynb` (Fig. 4) | `workflows/03_benchmark_evaluation/in_domain/` | `results/source_data/in_domain/` |
| **Fig. 5** (Block-count extrapolation) | `notebooks/main_figures.ipynb` (Fig. 5) | `workflows/03_benchmark_evaluation/block_extrapolation/` | `results/source_data/block_extrapolation/` |
| **Fig. 6** (Alignment of GNN representations with RPA correlations) | `notebooks/main_figures.ipynb` (Fig. 6) | `workflows/04_interpretability/` | `data/interpretability/`, `results/source_data/interpretability/` |
| **Fig. 7** (Cross-target $k^*$ transfer learning) | `notebooks/main_figures.ipynb` (Fig. 7) | `workflows/05_kstar_transfer/` | `results/source_data/kstar_transfer/` |
| **Figs. 8–9** (Stability-limit curves across composition & literature architectures) | `notebooks/main_figures.ipynb` (Figs. 8–9) | `workflows/06_composition_curves/` | `results/source_data/composition_curves/` |
| **SI Figs. S1–S23 & Tables** | `notebooks/si_figures.ipynb` | `workflows/02_model_selection/` | `results/source_data/model_selection/`, `results/tables/` |
| **Data Generation & Standalone RPA Solver** | — | `data/generation/`, `data/generation/rpa/` | `data/example/n_train_1k/`, `data/splits/` |

## Workflows Overview

- **`workflows/01_verification/`** — End-to-end bundle verification (`verify_bundle.py`) loading a frozen GNN checkpoint on `data/example/n_train_1k/`, response-table export (`export_response_data.py`), per-topology label-free preview and standalone subpanel rendering (`generate_label_free_preview.py`, `draw_figure2a_topologies.py`, `compose_figure2a_from_existing_pngs.py`, `draw_ood_representative_topologies.py`), and unified Fig. 3 topology/distribution rendering and four-panel composition (`redraw_ac_topologies_mpltex.py`, `redraw_bd_violin_seed43_mpltex.py`, `compose_acbd_four_panel.py`).
- **`workflows/02_model_selection/`** — Validation-only model selection, hyperparameter screening (including the resume-safe iterative local grid `gnn/run_iterative_local_grid_v2.py`), representation/descriptor ablations, canonical sequence caching and invariance verification (`transformer/prepare_records_cache.py`, `transformer/audit_polymer_type_canonicalization.py`, `transformer/test_transformer_polymer_type_canonicalization.py`), block-stratified and nested training-size scaling (`nested_scaling/run_gnn_nested_training_size.py`, `nested_scaling/run_mlp_nested_training_size.py`, `src/models/gnn_external_validation_worker.py`), and five-seed supplementary confirmation (`supplementary_confirmation/`) for the GNN (`gnn/`), descriptor MLP (`mlp/`), and canonical Transformer (`transformer/`). All families share the fixed 80k fitting pool, 20k internal validation set, and seeds `202601`–`202605`.
- **`workflows/03_benchmark_evaluation/`** — Frozen-checkpoint inference on the independent 2,000-sample seed-43 in-domain test set (`in_domain/evaluate_gnn.py`, `in_domain/evaluate_mlp.py`, `in_domain/evaluate_transformer.py`), on the 2,500-sample unconstrained 6–10-block out-of-distribution extrapolation set (`block_extrapolation/evaluate_gnn.py`, `block_extrapolation/evaluate_mlp_ood_6to10.py`, `block_extrapolation/evaluate_transformer.py`, `block_extrapolation/summarize_6to10_extrapolation.py`), and on the Supporting Information degree-controlled and higher-functionality benchmarks (`block_extrapolation/evaluate_high_branching.py`), plus mechanistic diagnosis of Transformer extrapolation failure (`block_extrapolation/analyze_transformer_6to10_extrapolation.py`).
- **`workflows/04_interpretability/`** — Alignment of the frozen GNN with RPA correlations (`run_abtab2_rpa_gnn.py`, `run_abtab2_rpa_gnn_finalmodel.py`, `finalize_abtab2_rpa_gnn_finalmodel.py`), leave-one-$\rho$ layerwise probes and PCA/Ridge sensitivity (`validate_abtab2_layerwise_leave_one_rho.py`, `run_abtab2_probe_sensitivity.py`), controlled 1–5-layer depth ablation (`train_depth_ablation.py`, `evaluate_depth_ablation.py`), matched block-placement counterfactuals (`run_block_placement_counterfactual.py`, `run_abtab2_matched_path_legal_histories.py`), and node-relabeling, canonical-indexing, and legal growth-history invariance audits (`test_c2_node_relabeling_sensitivity.py`, `audit_c2_canonical_indexing.py`, `run_seed43_growth_history_sensitivity.py`, `test_c2_legal_growth_history_seed43.py`).
- **`workflows/05_kstar_transfer/`** — Cross-target $k^*$ transfer learning (`train_c2_kstar_transfer.py`, `run_c2_kstar_transfer_5seeds.py`), five-seed scratch baselines and seed-43 evaluation (`run_c2_512_scratch_5seeds.py`, `evaluate_scratch_seed43.py`), frozen 512-dimensional GNN embedding MLP probes (`train_c2_512_embedding_mlp_probe.py`), five-seed label-budget curves (`train_kstar_label_curve_embedding_mlp.py`, `run_kstar_label_curve_5seeds.py`), and cross-protocol aggregation/plotting (`aggregate_and_plot_transfer.py`).
- **`workflows/06_composition_curves/`** — Five-seed GNN stability-limit predictions across composition grids and literature block-copolymer architectures (`generate_five_seed_phase_diagram_predictions.py`), plus Julia RPA recomputation (`recompute_rpa.py`, `rpa_calculator_julia.py`, `julia_generators/`).

Every workflow script exposes its CLI options via `--help`.

### Running the $k^*$ Transfer Probe from Raw Records

To reproduce the frozen-embedding $k^*$ probe from the Zenodo archives (`development_100k.tar.gz` and `final_in_domain_test_2k.zip`), unpack them directly under `data/datasets/` and run:

```bash
python -c "from pathlib import Path; Path('data/datasets').mkdir(parents=True, exist_ok=True)"
tar -xzf development_100k.tar.gz -C data/datasets
python -m zipfile -e final_in_domain_test_2k.zip data/datasets

# Build the graph caches (100,000 development records and 2,000 independent test records)
python workflows/05_kstar_transfer/train_c2_kstar_transfer.py \
  --prepare-data-cache-only --transfer-mode scratch --seed 202601 --device cpu \
  --output-dir results/cache/kstar_transfer \
  --train-cache results/cache/kstar_train_100k.pt \
  --test-cache results/cache/kstar_seed43_independent_2k.pt

# Fit the frozen-embedding MLP probe for seed 202601 (use --device cuda:0 on GPU)
python workflows/05_kstar_transfer/train_c2_512_embedding_mlp_probe.py \
  --seed 202601 --run-id 1 --device cpu \
  --output-dir results/cache/kstar_transfer/c2_512_embedding_mlp_probe/run01_seed202601
```

Reference outputs for seed `202601` are archived in `results/source_data/kstar_transfer/full_data/c2_512_embedding_mlp_probe_20260903/run01_seed202601/`. Repeat for seeds `202602`–`202605` before running `workflows/05_kstar_transfer/run_kstar_label_curve_5seeds.py` (supports `--dry-run`).

### Generating Raw Architectures and RPA Labels

The Julia architecture generators in `data/generation/` use Julia 1.12.7 (`data/generation/Project.toml`, `data/generation/Manifest.toml`):

```bash
julia --project=data/generation -e "using Pkg; Pkg.instantiate()"
julia --threads=1 data/generation/number_5.jl --count-per-block 2 --seed 42 --output-dir data/datasets/smoke_2to5
julia data/generation/generate_6block_transfer_test.jl --block-counts 6,7,8,9,10 --count-per-block 1 --seed 20260707 --output-dir data/datasets/smoke_ood
julia data/generation/generate_high_branching_test.jl --count-per-group 2 --seed 20261204 --output-dir data/datasets/smoke_high_branching
```

Generators refuse to overwrite existing output directories. Use `--threads=1` for deterministic small checks.

## Data Availability & Pretrained Checkpoints

### Bundled Directly in This Repository

- **Example raw records (`data/example/n_train_1k/`):** 1,000 paired MAT/YML records for loader verification and local CPU smoke tests.
- **Canonical splits & overlap audits (`data/splits/`):** Fixed 80k/20k development split (`development_fixed_80k_20k_seed42.npz`), block-stratified nested subsets (`block_stratified_nested/`), machine-readable release manifests (`release_manifests/`), split-construction scripts (`unified_sampling.py`, `build_leakage_free_test_2k.py`, `build_leakage_free_test_2w.py`), and the phase-diagram coordinate overlap audit (`audit_coordinate_points_in_100k.py`).
- **Pretrained five-seed checkpoints (`checkpoints/`):** Frozen weights and metadata for `seed202601`–`seed202605` across `checkpoints/gnn/`, `checkpoints/mlp/`, and `checkpoints/transformer/`.
- **Bundled analysis & figure data:** `data/architecture_distributions/`, `data/interpretability/`, `results/source_data/`, `results/tables/`, and `results/figures/`.

### Full Development, Validation, Independent Test & OOD Datasets (Zenodo)

Because the full raw MAT/YML datasets exceed Git repository size limits, the complete dataset archives are deposited on Zenodo at [https://doi.org/10.5281/zenodo.25103211](https://doi.org/10.5281/zenodo.25103211):

| Zenodo Archive | Extracted Directory under `data/datasets/` | Contents |
| --- | --- | --- |
| `development_100k.tar.gz` | `data/datasets/n_train_100k/` | 100,000 development architectures across 2–5 blocks (25,000 per block count), plus `fixed_dataset_splits_n_train_100k.pt` |
| `independent_training_size_validation_2k.zip` | `data/datasets/n_test_2k_leakage_free_seed42/` | 2,000 leakage-free validation architectures used for training-size comparisons (500 per block count across 2–5 blocks) |
| `final_in_domain_test_2k.zip` | `data/datasets/n_test_2k_leakage_free_seed43_independent/` | 2,000 independent final in-domain test architectures (nearly block-count-balanced: 510, 462, 514, and 514 across 2–5 blocks) |
| `ood_6to10blocks_uncapped_junction_degree_2500.zip` | `data/datasets/6to10blocks_500_each/` | 2,500 unconstrained out-of-distribution 6–10-block architectures (500 per block count, no junction-degree cap) |
| `ood_6to10blocks_degree_le4_2500.zip` | `data/datasets/6to10blocks_deg4_500_each/` | 2,500 degree-controlled ($d \le 4$) 6–10-block architectures used in the Supporting Information degree-isolation analysis |
| `ood_targeted_high_junction_degree_1500.zip` | `data/datasets/high_branching_500_each/` | 1,500 targeted higher-functionality architectures (500 each for 5-arm stars, 6-block 5-branch chains, and 6-arm stars) |
| `fixed_splits_and_selection_manifests.zip` | `data/splits/` | Canonical fixed 80,000/20,000 development split, strictly nested subsets, and validation/test selection manifests |

Extracting these archives directly under `data/datasets/` places each dataset at the exact default path expected by all full-scale training, model-selection, interpretability, transfer, and benchmark-evaluation scripts, allowing every workflow to run out of the box without path overrides:

```bash
python -c "from pathlib import Path; Path('data/datasets').mkdir(parents=True, exist_ok=True)"
tar -xzf development_100k.tar.gz -C data/datasets
python -m zipfile -e independent_training_size_validation_2k.zip data/datasets
python -m zipfile -e final_in_domain_test_2k.zip data/datasets
python -m zipfile -e ood_6to10blocks_uncapped_junction_degree_2500.zip data/datasets
python -m zipfile -e ood_6to10blocks_degree_le4_2500.zip data/datasets
python -m zipfile -e ood_targeted_high_junction_degree_1500.zip data/datasets
```

All figure-reproduction notebooks (`notebooks/main_figures.ipynb`, `notebooks/si_figures.ipynb`) and local verification checks run from bundled data without downloading the Zenodo archives.

### Wavelength and Wavevector Target Convention

Raw YAML records store the dimensionless instability wavelength $L^*/R_g$ under the legacy field name `k_star`. In `src/data_utils.py`, `task_type="k"` retains $L^*/R_g$, whereas `task_type="k_wavevector"` converts to the dimensionless wavevector before applying $\log_{10}$:

```text
k*Rg = 2*pi / (L*/Rg)
target = log10(k*Rg)
```

Do not apply this reciprocal conversion a second time to precomputed wavevector caches.

## License

This repository is distributed under the Apache License, Version 2.0 (see [`LICENSE`](LICENSE) and `data/generation/rpa/upstream/NOTICE`).
