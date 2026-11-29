# Learning the Graph for Relational Deep Learning, in PyG

<!-- Draft of the CS224W blog post (Medium). -->

*Harshal Kulkarni, CS224W project. Code:
[PyG `contrib` PR](https://github.com/HARSHALK2598/pytorch_geometric/tree/contrib/structural-optimizer),
[experiments](https://github.com/HARSHALK2598/cs224w-structural-optimizer).*

## Names used in this post

| Name | Meaning |
|---|---|
| **GraphSAGE baseline** | RelBench's standard GNN model, with nothing learned about the graph |
| **Structural optimizer** | the paper's method: the baseline plus four additions (Section 2) |
| **Paper's code**, **released model** | the authors' GitHub code, and the trained model they published |
| **Full-history test** | the paper's test setup: a prediction at time *t* may use every row before *t* |
| **RelBench cutoff test** | RelBench's standard setup: test predictions use only rows before the test period |

**Main assumption.** All numbers use the full-history test unless marked, because that is
how the paper's code evaluates. Section 5 explains why this matters.

## 1. Motivation

Relational deep learning (lectures 13–16) trains GNNs directly on databases. Every row
becomes a node and every foreign-key link becomes an edge. In rel-f1, for example, a
driver connects to their race results, standings and qualifying rows, and each result
connects to its race and constructor.

This graph comes from the schema, not from the task. The paper (Cheng & Luo, ICML 2026)
names two problems with it:
- **Information overload.** Many tables and columns are irrelevant to a given prediction,
  yet message passing averages them in.
- **Semantic fragmentation.** Rows that should inform each other can be many hops apart, or
  not linked at all. Two drivers with similar form, for example, share no edge.

Its answer is to learn the graph for each task, end to end, without changing the GNN.
Nothing in PyG does this at training time. PyG's explainers learn feature and edge masks
only after training, for one prediction at a time.

## 2. The structural optimizer

The GraphSAGE baseline has three steps: encode each row's columns into a vector, run
message passing over the database graph, and predict with an MLP. The structural
optimizer keeps all three and inserts its additions between them. For one node *v* (one
row) of table *T*, in order:

```
1. Encode the row      h_v = Encoder_T(columns of v) + time encoding          ∈ ℝ^d
2. Channel switches    h_v ← g_T ⊙ h_v      g_T ∈ [0,1]^d, one per channel    (learned dropout)
3. Table switch        h_v ← s_T · h_v      s_T ∈ [0,1], one per table        (drop a whole table)
4. Bottleneck          z_v = μ_T(h_v) + σ_T(h_v) ⊙ ε,   ε ~ N(0, I)          (compress; z_v = μ_T(h_v) at test)
5. Message passing     over the database's own edges, plus added edges;
                       each added edge type has its own on/off switch
6. Prediction head     ŷ_v = MLP(final embedding of v)
```

- **Channel switches (2)** scale each channel of the row's embedding. During training they
  act as a learned dropout; at test time, a channel whose switch ends below the cut-off is
  removed. The paper calls them column-level switches; its code, and our default, put them
  on embedding channels (Section 7).
- **Table switches (3)** keep or drop every row of a table at once.
- **The bottleneck (4)**, a variational information bottleneck, acts on each embedding after
  the switches. It turns h_v into a noisy, compressed z_v, which is what the GNN passes on,
  so only information the task needs survives.
- **Added edges (5)** are built for each batch from four templates:
  - *temporal*: each record links to the same entity's previous *m* records;
  - *two-hop shortcut*: A → B → C becomes a direct A → C edge;
  - *KNN*: each driver links to its *n* most similar drivers;
  - *behavioural*: drivers link when their linked rows look alike.

**How the switches work.** Each switch is a Hard-Concrete gate (Louizos et al.): a learned
logit, sampled during training so it stays differentiable. At test time a switch is open
if *sigmoid(logit) > threshold*. The paper's code tries six thresholds from 0.5 to 0.9 and
keeps the one that scores best on validation.

**The loss** adds a penalty on the expected number of open switches, and the bottleneck's
KL divergence, which pulls every *z_v* toward pure noise, *N(0, 1)*:

```
loss = task loss + λ · (expected number of open switches) + β · KL
KL   = Σ_tables  mean_over_rows  Σ_channels  KL( N(μ, σ²) ‖ N(0, 1) )
```

![Figure 1](figures/fig1_method.png)
*Figure 1. Around one driver in rel-f1, before and after the four additions (illustration;
which tables and columns switch off is learned per task).*

Course connections:
- Two-hop shortcuts are close to RelGNN's *atomic routes* (Chen et al., 2025): paths that let
  a source and a destination interact in a single hop.
- The rule that a prediction sees only earlier rows is the one the Relational Transformer
  (Ranjan et al., 2026) uses: "modeling is conditioned only on rows that were created prior
  to the target row".
- A separate convolution per relation type follows R-GCN (Schlichtkrull et al., 2018); the
  edge-type switches add a learned on/off per relation. InGram (Lee et al., 2023) also
  learns how relation types relate, as weighted affinities in a graph of relations.

## 3. Implementation in PyG

Each addition is its own module in `torch_geometric.contrib`, so it can be used alone:

| Class | Addition |
|---|---|
| `HardConcreteGate` | the switches (1, 3) |
| `RelationalFilter` | table and column switches (1) |
| `KNNEdges`, `BehavioralEdges`, `TwoHopEdges`, `TemporalContinuity` | added edges (2) |
| `GatedHeteroConv` | message passing with edge-type switches (3) |
| `VariationalBottleneck` | bottleneck (4) |
| `StructuralOptimizer` | all four, each behind a flag |

Usage on RelBench (from `examples/contrib/structural_optimizer_relbench.py`):

```python
from torch_geometric.contrib.nn.models import (KNNEdges, StructuralOptimizer,
                                               TwoHopEdges)
from torch_geometric.contrib.transforms import TemporalContinuity
from torch_geometric.contrib.utils import from_relbench

# The database graph, plus temporal edges (prefixed 'next__'):
data = TemporalContinuity()(from_relbench(dataset.get_db()))
schema = [et for et in data.edge_types if not et[1].startswith('next__')]
temporal = [et for et in data.edge_types if et[1].startswith('next__')]

model = StructuralOptimizer(
    data.node_types, schema, channels=64, out_channels=1,
    gated_tables=[nt for nt in data.node_types if nt != 'drivers'],
    templates=[KNNEdges('drivers', k=5), *TwoHopEdges.instances(schema)],
    injected_edge_types=temporal, template_gates=True, vib=True,
    lambda_table=1e-3, lambda_template=1e-3, beta_vib=1e-3)

# In the training loop, on a NeighborLoader batch:
pred = model(x_dict, batch.edge_index_dict, 'drivers', batch.batch_dict,
             batch['drivers'].seed_time, num_targets)
loss = task_loss(pred, y) + model.structural_loss()
```

Design choices:
- **Added edges respect time.** They are built per batch, inside each prediction's own
  sampled subgraph, so they only connect rows from before that prediction's date.
- **Closed means skipped.** A switched-off edge type is not computed at all, so pruning
  saves compute.
- **Off means baseline.** With every flag off, `StructuralOptimizer` is exactly the
  GraphSAGE baseline, and a test checks this.

Tests: `test/contrib` 92 passed, 11 skipped; experiment tests 61 passed. The full model is
also tested with `GATConv` and `GraphConv` as the convolution, and on CUDA when a GPU is
present (that case has not run on a GPU yet).

## 4. Results on rel-f1 driver-top3, and why

The task: will a driver finish in the top 3 in the next month? Test ROC-AUC, mean ± std
over 3 seeds unless marked. These rel-f1 runs predate the fixes of Section 7 (they used
per-column switches, a fixed switch temperature and cross-subgraph KNN edges); Section 8
revisits both rel-f1 tasks with the fixed implementation. We trained with three sets of
settings:
- **repo settings**: the paper's code's defaults, 2 GNN layers;
- **checkpoint settings**: the settings saved inside the released model, 1 layer, learning
  rate 3e-3;
- **tuned settings**: chosen by us on validation, 1 layer and switch penalty 1e-4.

| Model | Repo settings | Checkpoint settings | Tuned settings | Paper |
|---|---|---|---|---|
| GraphSAGE baseline, our implementation | 82.48 ± 5.75 | 90.22 ± 0.32 | **87.86 ± 0.83** | 81.48 ± 1.06 |
| Structural optimizer, our implementation | 88.06 ± 0.83 | 89.90 ± 0.99 | **88.48 ± 1.05** | 86.82 |
| Structural optimizer, paper's code (1 seed) | 84.52 | – | – | |
| Released model | – | 90.33 | – | |

Our implementation reproduces the released model, 89.90 vs 90.33, and beats the paper's
86.82. Once both models are tuned, though, the structural optimizer is only 0.6 points
above the baseline, within one standard deviation. Three mechanisms explain why.

**One GNN layer carries the signal.** Whether a driver finishes top 3 depends mainly on
their own recent results, standings and qualifying rows, all one hop away. A second layer
adds races, circuits and constructors. That brings little signal and many more nodes, and
with 1,353 training rows the model overfits. The baseline goes from 82.48 ± 5.75 with 2
layers to 87.86 ± 0.83 with 1.

**The switches can barely move.**
- A run is only 300 optimizer steps (6 per epoch, 50 epochs), and Adam moves a weight by at
  most about the learning rate per step.
- A switch starts at probability 0.88 (logit 2). At learning rate 1e-3 it can't go below
  0.846; to close at threshold 0.5 it would need about 2,000 steps. Every switch in our
  tuned runs ended between 0.848 and 0.878.
- So pruning comes only from the threshold search. A threshold like 0.86 falls in the small
  gap the penalty opened and closes the switches below it.
- The released model, at 0.86, keeps only the results, standings and qualifying tables:
  the same one-hop signal. Our runs with checkpoint settings did this for one seed, and kept
  almost everything for the other two, with equal scores.

![Figure 3](figures/fig3_switches.png)
*Figure 3. Every switch over one training run with the tuned settings (seed 0). The grey
lines are the six test-time cut-offs the threshold search tries.*

**Only driver-to-driver edges are active.**
- With one layer, only edges that point into the driver can change its prediction.
  - Temporal edges link results to results, and their information would need a second
    layer to reach the driver.
  - Two-hop shortcuts need paths of length two, which a one-layer subgraph doesn't have.
- We counted all 64,480 added edges in the test batches: every one was a KNN or
  behavioural driver-to-driver edge.
- These edges bring in other drivers' columns, such as nationality, which say little about
  next month's result. So with every switch open, the structural optimizer is essentially
  the baseline. With the paper's same-subgraph rule (Section 7), these edges disappear
  entirely on rel-f1, since each prediction's subgraph holds only one driver.

The last 2 points between our tuned baseline (87.86) and the checkpoint settings (90.22)
come from settings we did not tune: learning rate, hidden size, neighbour count and
penalties. Several checkpoint values fall outside the paper's own search ranges (Table 8).

## 5. The test setup is the main assumption

- Test predictions are monthly, from 2010-03 to 2013-03: the same 42 drivers, about 17
  times each.
- Under the full-history test, a 2012 prediction sees every race before 2012, including
  the races that decided that driver's earlier test labels. Under the RelBench cutoff test,
  it sees only rows before 2010.
- No prediction sees its own answer. We checked that no sampled row and no added edge comes
  from after a prediction's own date.
- But recent form is exactly the signal that matters (Section 4). The full-history test is
  therefore an easier task, and its scores are not comparable with RelBench numbers.

| Test ROC-AUC | Full-history test | RelBench cutoff test |
|---|---|---|
| Released model | 90.33 | 83.98 |
| Structural optimizer, paper's code, repo settings (1 seed) | 84.52 | 78.35 |
| Structural optimizer, our implementation, repo settings | 88.06 ± 0.83 | 75.11 ± 2.62 |
| GraphSAGE baseline, our implementation, repo settings | 82.48 ± 5.75 | 78.42 ± 0.89 |

Under the cutoff, the structural optimizer falls below the baseline. A plausible reason is
that its extra parameters fit recent-form signals that are up to three years stale under
the cutoff. We did not test this.

![Figure 2](figures/fig2_test_setups.png)
*Figure 2. Three of one driver's 30 monthly test predictions, and the rows each may read
under the two test setups.*

## 6. A second task: rel-f1 driver-dnf

The task: will a driver fail to finish (DNF) a race in the next month? We used the tuned
settings from driver-top3 unchanged, with the full-history test and 3 seeds.

| Test ROC-AUC | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|
| GraphSAGE baseline | 78.93 | 79.45 | 79.44 | **79.27 ± 0.30** |
| Structural optimizer | 79.45 | 79.46 | 79.47 | **79.46 ± 0.01** |
| Paper, structural optimizer | | | | 78.21 |
| Released model (checkpoint settings) | | | | 80.41 |

- Both models beat the paper's number, and are level with each other.
- No switch closed: with 2,250 training steps the switches moved further (to 0.59–0.83) but
  validation chose the 0.5 cut-off every time. The released model also keeps everything.
- The gap to the released model is not like-for-like: it used its own checkpoint settings.
- Under the RelBench cutoff test, the released model drops from 80.41 to 72.02.

## 7. rel-trial study-outcome: a failure, and what fixed it

The task: will a clinical trial succeed? Paper: baseline 69.44 ± 0.53, structural optimizer
72.35. No released model exists. The run needs 14+ GB of memory, so it ran on Kaggle CPUs.

**The first result was a clear failure.** With the settings from driver-top3, the
structural optimizer scored 59.13 ± 2.30 on test against the baseline's 66.57 ± 1.39, and
its training loss stayed near 0.65 for all 50 epochs: it learned almost nothing. A second
layer did not help (57.13); for the baseline it did (68.59), since a trial's conditions,
drugs and sponsors sit two hops away, behind link tables.

**Ablations found no single broken part.** Turning on one addition at a time (10 epochs),
each of the bottleneck, the switches and the added edges slowed training on its own
(training loss 0.639–0.644 against the baseline's 0.630). What they share is noise during
training, which a strong signal (rel-f1) survives and a weak one (rel-trial) does not.

**Comparing with the paper's code found five differences**, none fixed by the paper's text:

| | Paper's code | Our first version | Now |
|---|---|---|---|
| Bottleneck noise at the start | spread 0.37 for every row | spread ≈ 1.0, row-dependent | **as theirs** |
| Switch temperature | 2.0, lowered during training | fixed at 2/3 | **schedule as theirs** (option) |
| KNN and behavioural edges | within a prediction's own subgraph | also across subgraphs (never later ones) | **as theirs** (default) |
| Feature statistics (full-history test) | rows before the first training date | all rows | **as theirs** (default) |
| Column switches | per embedding channel | per database column | **per channel** (default) |
| Two-hop round trips A → B → A | included | excluded | excluded: through one foreign key they mostly return to the same row |

The bottleneck still hurt after its fix, even at weight 1e-4: its KL penalty is summed over
128 channels and 15 tables and outweighed the task loss. We turned it off for this task, as
the authors did for 5 of their 9 released models.

**Final round** (2 layers, 50 epochs, seed 0, the paper's penalties: column/table 1e-3,
edge types 1e-2):

| study-outcome | Validation | Test |
|---|---|---|
| GraphSAGE baseline | 65.87 | **68.29** |
| Structural optimizer, per-channel switches | 66.65 | **68.15** |
| Structural optimizer, per-column switches | 63.27 | 65.85 |
| Paper: baseline / structural optimizer | – | 69.44 / 72.35 |

- After the fixes, the structural optimizer trains normally and is level with the baseline.
- Per-channel switches act like a learned dropout on the embedding; per-column switches
  rescale the encoder's inputs every batch and train worse. Per-channel is now our default,
  at the cost of no longer saying which database columns matter.
- Nothing was pruned: every switch stayed on at the 0.5 cut-off, though the penalties were
  still falling at epoch 50.
- We remain about 1 point below the paper's baseline and 4 below its structural optimizer,
  with one seed and settings not tuned for this task.

**Other databases.** The authors released models for five more tasks, on rel-event, rel-hm,
rel-stack and rel-amazon. These databases have tens of millions of rows: building the
rel-event graph alone ran out of memory on a 33 GB machine (its friends table has 30
million rows). Running them needs a memory-saving graph loader and GPUs, which were beyond
our compute, so our results cover rel-f1 and rel-trial.

## 8. Where each addition helps, and why

With the fixed implementation and the released models' settings, the structural
optimizer beats the GraphSAGE baseline on both rel-f1 tasks. To find out which part of it
is responsible, we added one part at a time (3 seeds each). As a control, we also added
standard dropout to the embeddings, with p = 0.08, which matches the random scaling of
the channel switches at the start of training: a relative spread of 0.30.

| Test ROC-AUC, 3 seeds | driver-top3 | driver-dnf |
|---|---|---|
| GraphSAGE baseline | 90.02 ± 0.72 | 80.10 ± 0.41 |
| + standard dropout | 90.03 ± 0.63 | 80.65 ± 0.86 |
| + channel switches only | 90.43 ± 0.14 | 80.68 ± 1.63 |
| + table switches only | 89.39 ± 0.81 | 81.05 ± 0.96 |
| + bottleneck only | 89.95 ± 0.69 | **82.08 ± 0.20** |
| + added edges only | 90.12 ± 0.37 | 80.44 ± 0.86 |
| Full structural optimizer | **90.99 ± 0.44** | 81.44 ± 0.30 |
| Released model | 90.33 | 80.41 |

- **It is not generic regularization.** Matched dropout gives nothing on driver-top3 and an
  inconsistent +0.6 on driver-dnf.
- **On driver-top3, the gain comes from pruning, and only the combination prunes.** In two
  of three seeds the full model kept just the results, standings and qualifying tables,
  and no added edges, as the released model does. Those seeds scored 91.08 and 91.39; the
  seed that kept everything scored 90.52. Table switches alone never pruned anything. A
  top-3 finish depends on a driver's recent form, which sits in those three tables, so
  dropping the rest removes noise: the paper's "information overload" at work.
- **On driver-dnf, the gain comes from the bottleneck.** It is the only addition with a
  large, consistent effect: +2.0, with every seed between 81.9 and 82.3. Retiring from a
  race is largely random, so the signal is weak and spread out, and 11,411 training rows
  are easy to overfit. Compressing every embedding toward a simple prior removes detail the
  target cannot support. Nothing was pruned on this task.
- **What the trained bottleneck keeps.** We measured our own driver-dnf model (fixed
  implementation, released settings, β = 1e-3, seed 0; test 82.10) on the validation rows,
  computing each row's μ and σ from the trained bottleneck (medians over rows and channels;
  `experiments/benchmarks/bottleneck_stats.py`):

  | Table | Noise σ | Signal \|μ\| | Signal / noise \|μ\|/σ | Released model: σ, \|μ\|/σ |
  |---|---|---|---|---|
  | results | 1.70 | 0.34 | **0.20** | 1.66, 0.18 |
  | drivers | 2.26 | 0.27 | 0.12 | 1.75, 0.21 |
  | standings | 2.36 | 0.26 | 0.11 | 2.09, 0.13 |
  | qualifying | 1.87 | 0.12 | **0.07** | 1.60, 0.09 |

  The last column is the authors' released driver-dnf model, measured the same way with
  their code on the same validation subgraphs.

  - The training noise is heavy: σ grew from 0.37 at the start to about 2, above the
    prior's 1, while |μ| stays near 0.1–0.3 (embeddings entering are about 0.6). Each
    channel is mostly noise during training; at test time z = μ and the noise is off. Like
    dropout, this stops the model memorizing the details of a noisy target.
  - The bottleneck ranks the tables: it keeps a lot of *results*, which holds a driver's
    past finishing statuses, earlier retirements included, and the least of *qualifying*.
    The released model shows the same ranking, except that it keeps the most of
    *drivers*.
  - Open question: the KL penalizes σ above 1, yet σ grew above 1, in the released model
    too (1.6–2.1), so this is a property of the method rather than of our implementation.
    A possible reason is the LayerNorm after each message-passing layer, which removes
    overall scale; we have not tested it. (One model each, one task.)
- **On rel-trial, the same bottleneck hurt** (Section 7). The KL term is summed over every
  table and channel (Section 2), so its size grows with the database:

  | | Tables | Channels | KL terms summed |
  |---|---|---|---|
  | rel-f1, released settings | 9 | 64 | 576 |
  | rel-trial | 15 | 128 | 1,920 |

  The same β therefore compresses rel-trial about 3× harder than rel-f1, which drowned its
  weak signal. Dividing the KL by tables × channels would make β mean "how hard to compress,
  per channel" on every database, so one value could carry over between tasks. This adds no
  new capability (it is the same as re-choosing β per database), and we have not tested
  it.
- **Added edges never helped (+0.1, +0.3).** On these tasks they cannot: a prediction's
  subgraph contains one driver, so KNN and behavioural edges have nothing to link, and with
  one layer, temporal and two-hop edges never reach the driver. The paper's idea for
  semantic fragmentation needs tasks where many entities of one type meet in a subgraph,
  such as users who share events or friends. We did not test those.

Caveats: 3 seeds per arm; validation scores differ by at most about 0.5 points between
arms, so only the bottleneck on driver-dnf is both large and consistent.

## 9. Takeaways

1. With the authors' settings, our PyG implementation beats the released models on both
   rel-f1 tasks (91.0 vs 90.3 on driver-top3, 81.4 vs 80.4 on driver-dnf, 3 seeds), and
   prunes driver-top3 the same way.
2. Details the paper leaves open matter: on rel-trial, differences from the authors' code
   (noise scale, temperature schedule, edge scope, feature statistics, switch granularity)
   decided whether the method learned at all.
3. The method's parts help on different tasks for different reasons: switches when the
   signal sits in a few tables, the bottleneck when the target is noisy and spread out.
   Neither is generic regularization.
4. Added edges, the paper's answer to semantic fragmentation, need tasks where many
   entities of one type share a subgraph; on driver and trial tasks they add nothing.
5. With settings tuned for another task, the full model is only level with a tuned
   baseline (rel-trial, Section 7); its strengths, especially the bottleneck's weight,
   depend on the task.

## References

- Y. Cheng and S. Luo. *What Makes a Desired Graph for Relational Deep Learning?* ICML 2026.
  [arXiv:2606.08491](https://arxiv.org/abs/2606.08491)
- M. Fey, W. Hu, K. Huang, J. E. Lenssen, R. Ranjan, J. Robinson, R. Ying, J. You et al.
  *Relational Deep Learning: Graph Representation Learning on Relational Databases.*
  ICML 2024. [arXiv:2312.04615](https://arxiv.org/abs/2312.04615)
- J. Robinson, R. Ranjan, W. Hu, K. Huang, J. Han, A. Dobles, M. Fey, J. E. Lenssen et al.
  *RelBench: A Benchmark for Deep Learning on Relational Databases.* NeurIPS 2024 Datasets
  and Benchmarks. [arXiv:2407.20060](https://arxiv.org/abs/2407.20060)
- W. L. Hamilton, R. Ying and J. Leskovec. *Inductive Representation Learning on Large
  Graphs* (GraphSAGE). NeurIPS 2017. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216)
- C. Louizos, M. Welling and D. P. Kingma. *Learning Sparse Neural Networks through L0
  Regularization* (Hard-Concrete gates). ICLR 2018.
  [arXiv:1712.01312](https://arxiv.org/abs/1712.01312)
- A. A. Alemi, I. Fischer, J. V. Dillon and K. Murphy. *Deep Variational Information
  Bottleneck.* ICLR 2017. [arXiv:1612.00410](https://arxiv.org/abs/1612.00410)
- T. Chen, C. Kanatsoulis and J. Leskovec. *RelGNN: Composite Message Passing for Relational
  Deep Learning.* ICML 2025. [arXiv:2502.06784](https://arxiv.org/abs/2502.06784)
- R. Ranjan, V. Hudovernik, M. Znidar, C. Kanatsoulis, R. Upendra, M. Mohammadi, J. Meyer,
  T. Palczewski et al. *Relational Transformer: Toward Zero-Shot Foundation Models for
  Relational Data.* ICLR 2026. [arXiv:2510.06377](https://arxiv.org/abs/2510.06377)
- M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov and M. Welling.
  *Modeling Relational Data with Graph Convolutional Networks* (R-GCN). ESWC 2018.
  [arXiv:1703.06103](https://arxiv.org/abs/1703.06103)
- J. Lee, C. Chung and J. J. Whang. *InGram: Inductive Knowledge Graph Embedding via
  Relation Graphs.* ICML 2023. [arXiv:2305.19987](https://arxiv.org/abs/2305.19987)
