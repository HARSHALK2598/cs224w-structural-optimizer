# Learning the Graph for Relational Deep Learning

CS224W project (Project 3): a PR to `torch_geometric.contrib` implementing the structural
optimizer of *What Makes a Desired Graph for Relational Deep Learning?* (Cheng & Luo, ICML
2026, arXiv:2606.08491), plus a blog post. Author: Harshal Kulkarni.

**Start here**

- The code: [pyg-team/pytorch_geometric#10950](https://github.com/pyg-team/pytorch_geometric/pull/10950)
  (and the small fix it needs, [#10949](https://github.com/pyg-team/pytorch_geometric/pull/10949))
- The blog post: [`report/blog.md`](report/blog.md) (also submitted as a Medium draft)
- How every number was produced: [`experiments/results/README.md`](experiments/results/README.md)

This repository holds the experiments behind the blog; the library code lives in the PR.

| Repository | Contents |
|---|---|
| this one | experiments, configs, results, the blog post, proposal |
| [`HARSHALK2598/pytorch_geometric`](https://github.com/HARSHALK2598/pytorch_geometric/tree/contrib/structural-optimizer), branch `contrib/structural-optimizer` | the library code and its tests: [pyg-team/pytorch_geometric#10950](https://github.com/pyg-team/pytorch_geometric/pull/10950) |
| same fork, branch [`fix/from-relbench-time-units`](https://github.com/HARSHALK2598/pytorch_geometric/tree/fix/from-relbench-time-units) | a fix to `from_relbench` for pandas 3: [pyg-team/pytorch_geometric#10949](https://github.com/pyg-team/pytorch_geometric/pull/10949) |

## Layout

```
report/blog.md             the blog post; figures in report/figures/
experiments/train.py       single entry point (Base, --model filter, --inject ...)
experiments/sweep.py       resumable grid runner (YAML configs in experiments/sweeps/)
experiments/kaggle/        runs a sweep config as a Kaggle notebook
experiments/gcp/           GPU check on a Google Cloud VM
experiments/benchmarks/    memory probe, bottleneck statistics, scoring the authors' models
experiments/figures/       the blog's figures
experiments/colab_*.ipynb  Colab notebooks: colab_dataset.ipynb runs any task; colab_authors_weights.ipynb scores the released models
experiments/tests/         tests of the experiment code
experiments/results/       one CSV row per run; index in experiments/results/README.md
proposal/                  proposal.tex
scripts/                   setup_env.sh, download_data.py
```

## Setup

```bash
bash scripts/setup_env.sh --data      # CPU torch, the PyG fork (editable), RelBench, rel-f1
source .venv/bin/activate
pytest pytorch_geometric/test/contrib experiments/tests -q
python experiments/train.py --task driver-top3 --smoke
```

## Components (`torch_geometric/contrib/`)

All merged on `contrib/structural-optimizer`.

| Class | Role | File |
|---|---|---|
| `HardConcreteGate` | the learned on/off switches | `nn/models/hard_concrete.py` |
| `RelationalFilter` | channel (or column) and table switches | `nn/models/relational_filter.py` |
| `VariationalBottleneck` | per-table variational information bottleneck | `nn/models/variational_bottleneck.py` |
| `KNNEdges`, `BehavioralEdges`, `TwoHopEdges` | added edges, built per batch | `nn/models/edge_injection.py` |
| `TemporalContinuity` | added temporal edges (a transform) | `transforms/temporal_continuity.py` |
| `GatedHeteroConv` | message passing with a switch per added relation | `nn/conv/gated_hetero_conv.py` |
| `StructuralOptimizer` | all of the above, each behind a flag | `nn/models/structural_optimizer.py` |

## Results (test ROC-AUC, full-history test)

| Task | Structural optimizer | GraphSAGE baseline | Released model | Paper |
|---|---|---|---|---|
| rel-f1 driver-top3 (6 seeds) | 90.51 ± 0.86 | 90.03 ± 0.71 | 90.33 | 86.82 |
| rel-f1 driver-dnf (6 seeds) | 81.34 ± 0.47 | 80.20 ± 0.52 | 80.41 | 78.21 |
| rel-trial study-outcome (1 seed) | 68.15 | 68.29 | – | 72.35 |
| rel-stack user-engagement (1 seed, released settings) | 90.43 | 90.55 | 90.48 | 91.62 |

rel-f1: 3 seeds on CPU during development and 3 on an NVIDIA L4 with the final PR code, same
settings. Details, including what each part contributes: the blog (`report/blog.md`, Section 4)
and `experiments/results/README.md`.

## Rubric checklist

PR (50)
- [x] Correctness: `test/contrib` passes on CPU (92 passed, 11 skipped) and on an NVIDIA L4
  (94 passed); PyG's pre-commit hooks, `mypy` and the docs build show no issues in the changed
  files; matches the authors' released models on rel-f1 driver-top3, driver-dnf and rel-stack
  user-engagement
- [x] Documentation: PyG docstrings (math, `Args:`, shapes, `Example:`) for every public class
- [x] Integration: `HeteroData`, `NeighborLoader`, any bipartite convolution (GAT and
  GraphConv tested), CPU and CUDA, `CHANGELOG.md`
- [x] Ease of use: one class with every step behind a flag (all off = the GraphSAGE
  baseline); `examples/contrib/structural_optimizer_relbench.py`
- [x] Upstream PRs opened: [#10950](https://github.com/pyg-team/pytorch_geometric/pull/10950),
  [#10949](https://github.com/pyg-team/pytorch_geometric/pull/10949)

Blog (25) + Medium (5)
- [x] Motivation and method, implementation, code snippets, figures (`report/blog.md`)
- [x] Medium draft under the account `harshalk2598`
