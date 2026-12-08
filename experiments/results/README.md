# Results

ROC-AUC × 100, mean ± std over seeds (one value: one seed). Settings are chosen on validation;
test is read once per run. Each folder has `results.csv` (one row per run); sweep folders
also have `summary.csv`, `env.json` (versions, device, commits) and per-run `logs/`. All runs
use the full-history test (`--full-db --strict-time`) unless marked.

## Fixed implementation (the blog's results)

Fixed implementation: per-channel switches, same-subgraph added edges, early-row feature
statistics, the switch temperature schedule and the bottleneck's noise start (blog, Section 7).

| Folder | What | Validation | Test |
|---|---|---|---|
| `sweeps/gpu_driver-top3` | final PR code on an NVIDIA L4, released settings, 3 seeds: baseline / full (1 of 3 seeds pruned) | 89.48 ± 0.29 / 89.55 ± 0.59 | 90.04 ± 0.87 / 90.03 ± 0.98 |
| `sweeps/gpu_driver-dnf` | the same on driver-dnf | 80.53 ± 0.26 / 80.39 ± 0.33 | 80.29 ± 0.69 / 81.25 ± 0.66 |
| `sweeps/released_rel-stack_user-engagement` | rel-stack, the released checkpoint's settings (2 layers, 128 neighbours, 256 channels, every penalty 0, bottleneck off), NVIDIA L4, seed 0: baseline / full (released model: 90.48) | 90.19 / 90.07 | 90.55 / 90.43 |
| `sweeps/attribution_driver-top3` | released settings, 3 seeds: baseline / + dropout 0.08 / + channel switches / + table switches / + bottleneck / + added edges / **full** | 89.03 ± 0.26 / 89.29 ± 0.18 / 89.27 ± 0.44 / 89.33 ± 0.19 / 89.49 ± 0.12 / 89.28 ± 0.31 / 89.27 ± 0.27 | 90.02 ± 0.72 / 90.03 ± 0.63 / 90.43 ± 0.14 / 89.39 ± 0.81 / 89.95 ± 0.69 / 90.12 ± 0.37 / **90.99 ± 0.44** |
| `sweeps/attribution_driver-dnf` | the same on driver-dnf | 80.55 ± 0.08 / 80.39 ± 0.24 / 80.40 ± 0.23 / 80.34 ± 0.47 / 80.83 ± 0.14 / 80.30 ± 0.29 / 80.73 ± 0.06 | 80.10 ± 0.41 / 80.65 ± 0.86 / 80.68 ± 1.63 / 81.05 ± 0.96 / **82.08 ± 0.20** / 80.44 ± 0.86 / 81.44 ± 0.30 |
| `sweeps/released_driver-top3` | released settings, seed 0: baseline / full (prunes to 3 tables, 0 added edges) | 88.79 / 89.18 | 89.44 / 91.35 |
| `sweeps/released_driver-dnf` | released settings, seed 0: baseline / full (checkpoints used by `benchmarks/bottleneck_stats.py`) | 80.55 / 81.09 | 79.93 / 82.10 |
| `sweeps/final_{base,channel,column}_study-outcome` | rel-trial, 2 layers, 50 epochs, paper's penalties, bottleneck off, seed 0: baseline / full, per-channel / full, per-column | 65.87 / 66.65 / 63.27 | 68.29 / 68.15 / 65.85 |
| `sweeps/allfix_{base,vib0,vib1e-4}_study-outcome` | rel-trial, 1 layer, 10 epochs: baseline / full, bottleneck off / full, bottleneck 1e-4 | 61.47 / 62.21 / 58.99 | 61.88 / 63.33 / 60.51 |
| `sweeps/fixcheck_{A,B,C,F}_study-outcome` | rel-trial, 10 epochs, after the first two fixes: + bottleneck / + switches / + added edges / full | 58.38 / 61.28 / 58.91 / 57.66 | 56.67 / 59.55 / 61.93 / 59.75 |
| `switch_history` | every switch's value per epoch, the full model of `gpu_driver-top3` (released settings, seed 0, CPU), blog Figure 2 | – | – |
| `authors_weights` | the authors' released models, scored on RelBench's test labels | – | driver-top3 90.33, driver-dnf 80.41 |

Released models for comparison: driver-top3 90.33, driver-dnf 80.41, rel-stack user-engagement 90.48. Paper: driver-top3
86.82, driver-dnf 78.21, study-outcome 72.35 (its baseline: 81.48, 74.53, 69.44).

## rel-trial study-outcome before the fixes (Kaggle CPU)

| Folder | What | Validation | Test |
|---|---|---|---|
| `sweeps/tuned_rel-trial_study-outcome` | driver-top3's tuned settings, 3 seeds: baseline / full | 64.92 ± 0.36 / 58.77 ± 0.34 | 66.57 ± 1.39 / 59.13 ± 2.30 |
| `sweeps/layers2_{base,optimizer}_study-outcome` | 2 layers, seed 0: baseline / full (paper's penalties) | 65.71 / 58.79 | 68.59 / 57.13 |
| `sweeps/ablate_{A,B,C,D}_study-outcome` | 10 epochs: + bottleneck / + switches / + added edges / all but the bottleneck | 59.12 / 60.76 / 58.83 / 60.09 | 60.23 / 58.89 / 62.97 / 63.20 |

## rel-f1 before the fixes

| Folder | What | Validation | Test |
|---|---|---|---|
| `sweeps/tuned_base_driver-top3` | baseline: 2 layers last / 1 layer uniform / 1 layer last, 3 seeds | 79.03 ± 0.25 / 81.63 ± 0.30 / 81.03 ± 0.56 | 83.32 ± 5.07 / 87.86 ± 0.83 / 88.14 ± 0.71 |
| `sweeps/tuned_full_driver-top3` | full, 1 layer, λ 1e-4 / 1e-3 / 1e-2, 3 seeds | 81.84 ± 0.29 / 81.06 ± 1.08 / 81.21 ± 1.03 | 88.48 ± 1.05 / 87.75 ± 0.63 / 88.42 ± 0.57 |
| `sweeps/tuned_rel-f1_driver-dnf` | driver-dnf with driver-top3's tuned settings, 3 seeds: baseline / full | 73.23 ± 0.48 / 71.79 ± 0.18 | 79.27 ± 0.30 / 79.46 ± 0.01 |

## Earliest runs (fractions, not × 100; mostly RelBench's cutoff test, 20–30 epochs, per-column switches)

| Folder | What | Runs | Settings | Validation | Test |
|---|---|---|---|---|---|
| `base_dedup_encoder` | Base with `--dedup-encoder` (same accuracy, 2.5× faster) | 5 seeds | 20 epochs, RelBench defaults, CPU | 0.7865 ± 0.0070 | 0.7923 ± 0.0197 |
| `base_nan_safe_numerical` | Base with `--nan-safe-numerical` | 5 seeds | as above | 0.7833 ± 0.0093 | 0.7826 ± 0.0208 |
| `filter_gates_open_exact` | Base twice and gates-fixed-at-1 once, seed 0 (CPU runs are not bit-for-bit repeatable; exactness is a unit test) | 3 | 20 epochs, CPU | 0.7884, 0.7884 / 0.7864 | 0.7713, 0.7606 / 0.7701 |
| `sweeps/filter_gates_open_5seeds` | the same over 5 seeds (Base / gates open) | 10 | 20 epochs, CPU | 0.7849 ± 0.0161 / 0.7853 ± 0.0177 | 0.7888 ± 0.0228 / 0.7925 ± 0.0161 |
| `filter_dryruns` | filter dry runs that set gate start 5 and gate lr 0.1 | 7 | seed 0, 20 epochs, CPU | – | – |
| `sweeps/stageA_base_driver-top3` | Base: lr {1e-4, 1e-3, 1e-2} × hidden {64, 128, 256} | 27 | 3 seeds, 30 epochs, CPU | best lr 1e-2, hidden 64: 0.7880 ± 0.0053 | – |
| `sweeps/stageB_filter_driver-top3` | filter at stage A's best: λ × λ_s ∈ {1e-4, 1e-3, 1e-2}² | 27 | 3 seeds, 30 epochs, T4 | best λ = λ_s = 1e-4: 0.7932 ± 0.0154 | – |
| `sweeps/stageC_final_driver-top3` | the two winners on fresh seeds 10–14 | 10 | 30 epochs, T4 | Base 0.7849 ± 0.0081 / filter 0.7901 ± 0.0142 (p = 0.50) | Base 0.7657 ± 0.0396 / filter 0.7719 ± 0.0411 |
| `sweeps/probe_quick_knn_driver-top3` | Base / + KNN (n = 10), RelBench defaults (lr 5e-3, hidden 128); did not converge (best epoch = last) | 6 | seeds 0–2, 10 epochs, CPU | 0.7708 ± 0.0337 / 0.6932 ± 0.0619 | 0.7779 ± 0.0187 / 0.7718 ± 0.0438 |
| `sweeps/probe_knn_stageC_driver-top3` | + KNN (n = 10) with stage C's settings; compare with stage C's Base | 5 | seeds 10–14, 30 epochs, CPU | 0.7522 ± 0.0134 (Base 0.7849 ± 0.0081, Welch p = 0.003) | 0.7842 ± 0.0216 |
| `sweeps/protocol_driver-top3` | Base / full model, authors' default config, RelBench cutoff | 6 | seeds 0–2, 50 epochs, CPU | 0.8099 ± 0.0133 / 0.8197 ± 0.0048 | 0.7842 ± 0.0089 / 0.7511 ± 0.0262 |
| `sweeps/protocol_full_db_driver-top3` | the same on the authors' protocol (`--full-db --strict-time`) | 6 | as above | 0.7960 ± 0.0057 / 0.8148 ± 0.0050 | 0.8248 ± 0.0575 / 0.8806 ± 0.0083 |
| `sweeps/released_config_driver-top3` | Base / full model, the released checkpoint's config, threshold on validation, authors' protocol | 6 | seeds 0–2, 50 epochs, CPU | 0.8924 ± 0.0014 / 0.8948 ± 0.0056 | 0.9022 ± 0.0032 / 0.8990 ± 0.0099 |
| `authors_protocol` | the authors' code (030b07c) trained here, Base and full model, scored on both protocols | 5 rows | seed 42, CPU | – | full model 0.8452 (theirs) / 0.7835 (cutoff) |

Paper (Table 1, test): Base 0.8148 ± 0.0106, filtering 0.8466 ± 0.0061.

All runs from stage A on use `--dedup-encoder --nan-safe-numerical`; gated runs use gate
start 5, gate lr 0.1, temperature 2/3.

## The authors' released models

`authors_weights/`: the authors' code (cy623/Structural_Optimizer_RDL @ `030b07c`, run unmodified in its own environment) with their released weights; test ROC-AUC (%) scored by `experiments/benchmarks/score_authors_predictions.py` against RelBench's test labels (checked against RelBench's evaluator). One model per task, so no std.

| Task | Their weights | Paper (Ours) | Run |
|---|---|---|---|
| rel-f1 driver-top3 | 90.33 | 86.82 | CPU |
| rel-f1 driver-dnf | 80.41 | 78.21 | CPU |
| rel-stack user-engagement | 90.48 | 91.62 | NVIDIA L4, `experiments/gcp/authors_weights.sh` |

The other 6 released models (rel-event, rel-hm, rel-stack user-badge, rel-amazon): `experiments/colab_authors_weights.ipynb`. No weights were released for rel-trial study-outcome or rel-avito user-visits / user-clicks.
