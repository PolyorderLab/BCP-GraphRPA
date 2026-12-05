# Figure Generation Notebooks

This directory contains the two Jupyter notebooks that regenerate the manuscript and Supplementary Information figures from bundled numerical data.

## Execution Instructions

Run Jupyter from the **repository root** with the project environment active so all relative paths resolve cleanly:

```bash
conda activate tapd
python -m notebook notebooks/
```

Or execute non-interactively with `nbconvert`:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/main_figures.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/si_figures.ipynb
```

- All data figures read bundled CSV, JSON, NPZ, and YAML inputs under `data/` and `results/source_data/` and render directly with Matplotlib on CPU without retraining.
- Generated outputs are saved under `results/reproduced/` without modifying any bundled numerical inputs.
- Main Figs. 1 and 2 are editable vector schematics stored in `results/GINE_concise_editable.pptx`; `main_figures.ipynb` displays their exported images inline.
- Typography and spacing in regenerated panels may differ slightly from the final typeset manuscript artwork, while all plotted numerical values match the reported results.

## Main-Text Figures (`main_figures.ipynb`)

| Paper Figure | Description | Primary Bundled Inputs |
| --- | --- | --- |
| **Fig. 1** | Chain architecture and junction–block graph representation (schematic) | `results/GINE_concise_editable.pptx`, `results/figures/schematics/figure1_architecture_representation.png` |
| **Fig. 2** | GINE encoder architecture (schematic) | `results/GINE_concise_editable.pptx`, `results/figures/schematics/figure9_gine_encoder.png` |
| **Fig. 3** | Architecture-space and $(\chi N)^*$ response distributions | `data/architecture_distributions/architecture/`, `data/architecture_distributions/responses/` |
| **Fig. 4** | Independent seed-43 test-set model comparison (GNN, MLP, Transformer) | `results/source_data/in_domain/` |
| **Fig. 5** | Block-count and higher-functionality branching extrapolation | `results/source_data/block_extrapolation/`, `results/source_data/block_extrapolation/high_branching/` |
| **Fig. 6** | Alignment of GNN representations with RPA correlations | `data/interpretability/rpa/`, `data/interpretability/legal_histories/` |
| **Fig. 7** | Cross-target $k^*$ transfer learning and label-budget efficiency | `results/source_data/kstar_transfer/main_evidence/`, `results/source_data/kstar_transfer/full_data/` |
| **Fig. 8** | Stability-limit curves across composition for model architectures | `results/source_data/composition_curves/five_seed_phase_diagram_predictions.json` |
| **Fig. 9** | Stability-limit predictions for literature block-copolymer architectures | `results/source_data/composition_curves/five_seed_phase_diagram_predictions.json` |

## Supplementary Information Figures (`si_figures.ipynb`)

| Paper Figure | Description | Primary Bundled Inputs |
| --- | --- | --- |
| **Fig. S1** | In-domain all-seed parity plots | `results/source_data/in_domain/` |
| **Fig. S2** | In-domain signed relative error distributions | `results/source_data/in_domain/` |
| **Fig. S3** | GNN training histories (5 seeds) | `results/source_data/in_domain/gnn_training_histories/` |
| **Fig. S4** | Descriptor MLP training histories (5 seeds) | `results/source_data/in_domain/mlp/` |
| **Fig. S5** | Canonical Transformer training histories (5 seeds) | `results/source_data/in_domain/transformer/` |
| **Fig. S6** | 6–10-block extrapolation all-seed parity plots | `results/source_data/block_extrapolation/` |
| **Fig. S7** | ABTAB2 grid-wise robustness for mechanistic alignment | `data/interpretability/rpa/` |
| **Fig. S8** | Limited-label ($N = 100$) $k^*$ transfer all-seed parity | `results/source_data/kstar_transfer/limited_n100/` |
| **Fig. S9** | Limited-label ($N = 100$) $k^*$ transfer signed relative error | `results/source_data/kstar_transfer/limited_n100/` |
| **Fig. S10** | Full-data $k^*$ transfer all-seed parity | `results/source_data/kstar_transfer/full_data/` |
| **Fig. S11** | Full-data $k^*$ transfer signed relative error | `results/source_data/kstar_transfer/full_data/` |
| **Fig. S12** | GNN hyperparameter screening | `results/source_data/model_selection/gnn/` |
| **Fig. S13** | GNN graph-representation ablations | `results/source_data/model_selection/gnn/` |
| **Fig. S14** | GNN nested training-size scaling | `results/source_data/model_selection/nested_scaling/gnn/` |
| **Fig. S15** | Descriptor screening (part A) | `results/source_data/model_selection/mlp/descriptor_selection_80k/` |
| **Fig. S16** | Descriptor screening (part B) | `results/source_data/model_selection/mlp/descriptor_selection_80k/` |
| **Fig. S17** | Descriptor screening (part C) | `results/source_data/model_selection/mlp/descriptor_selection_80k/` |
| **Fig. S18** | Descriptor selection signals | `results/source_data/model_selection/mlp/descriptor_selection_80k/` |
| **Fig. S19** | MLP hyperparameter screening | `results/source_data/model_selection/mlp/hyperparameter_selection_80k/` |
| **Fig. S20** | MLP nested training-size scaling | `results/source_data/model_selection/nested_scaling/mlp/` |
| **Fig. S21** | Descriptor group/feature ablation | `results/source_data/model_selection/mlp/ablation_validation_only/` |
| **Fig. S22** | Transformer hyperparameter screening | `results/source_data/model_selection/transformer/` |
| **Fig. S23** | Transformer nested training-size scaling | `results/source_data/model_selection/nested_scaling/transformer/` |
