# Learning the Graph for Relational Deep Learning, in PyG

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
how the paper's code evaluates. Section 7 explains why this matters.

## 1. Motivation

**GNNs in one paragraph.** A graph neural network (GNN) learns a vector, an *embedding*,
for every node. In each layer, every node collects the embeddings of its neighbours (the
*messages*), aggregates them, for example by a sum or mean, and combines the result with
its own embedding through a small learned network. This is *message passing*. After *k*
layers, a node's embedding summarizes its *k*-hop neighbourhood, and a final layer turns it
into a prediction. When nodes and edges come in several types, a *heterogeneous* GNN keeps
separate weights for each edge type; RelBench's standard model does this with GraphSAGE
(Hamilton et al., 2017) layers.

Relational deep learning (Fey et al., 2024) trains GNNs directly on databases. Every row
becomes a node and every foreign-key link becomes an edge. In rel-f1, for example, a
driver connects to their race results, standings and qualifying rows, and each result
connects to its race and constructor. Each prediction has a time: to predict a driver's
next month, the model samples a subgraph around that driver using only rows from before
the prediction date, then runs message passing on it.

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
  on embedding channels (Section 6).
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

| Class | Step in Section 2 |
|---|---|
| `HardConcreteGate` | every switch (steps 2, 3 and 5) |
| `RelationalFilter` | channel and table switches (steps 2 and 3) |
| `VariationalBottleneck` | bottleneck (step 4) |
| `KNNEdges`, `BehavioralEdges`, `TwoHopEdges`, `TemporalContinuity` | added edges (step 5) |
| `GatedHeteroConv` | message passing with a switch per added edge type (step 5) |
| `StructuralOptimizer` | all of the above, each behind a flag |

Usage on RelBench (from `examples/contrib/structural_optimizer_relbench.py`):

```python
from torch_geometric.contrib.nn.models import (KNNEdges, StructuralOptimizer,
                                               TwoHopEdges)
from torch_geometric.contrib.transforms import TemporalContinuity
from torch_geometric.contrib.utils import from_relbench

# The database graph, plus temporal edges (prefixed 'next_'):
data = TemporalContinuity()(from_relbench(dataset.get_db()))
schema = [et for et in data.edge_types if not et[1].startswith('next_')]
temporal = [et for et in data.edge_types if et[1].startswith('next_')]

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

Three pieces of the code show how the additions work (abridged from the PR).

**A switch that can be exactly 0 and still learn.** `HardConcreteGate` samples a
"stretched" sigmoid: noise is pushed through the logit, stretched to the interval
(γ, ζ) = (−0.1, 1.1) and clipped to [0, 1]. Clipping makes exactly 0 and exactly 1 likely
outcomes, while the logit still gets gradients through the noise (the reparameterization
trick). At test time the switch is a plain threshold:

```python
def forward(self):
    if not self.training:  # Test time: a hard 0/1 switch.
        return (self.logit.sigmoid() > self.threshold).float()
    eps = torch.finfo(self.logit.dtype).eps
    u = torch.rand(self.num_gates).clamp(eps, 1. - eps)  # Uniform noise.
    s = ((u.log() - (-u).log1p() + self.logit) / self.temperature).sigmoid()
    return (s * (self.zeta - self.gamma) + self.gamma).clamp(0., 1.)

def l0_penalty(self):  # Expected number of open switches; differentiable.
    shift = self.temperature * math.log(-self.gamma / self.zeta)
    return (self.logit - shift).sigmoid().sum()
```

**The bottleneck: a learned mean and noise level per table.** `VariationalBottleneck` has
two linear maps per table, one for the mean μ and one for the log-variance. Training
samples z = μ + σ·ε; testing uses z = μ. The KL term to N(0, 1) is summed over channels and
averaged over a table's rows. The log-variance map starts with zero weights and bias −2,
so every row begins with the same small noise σ = e⁻¹ ≈ 0.37, as in the authors' code:

```python
mu = self.mu[node_type](x)
logvar = self.logvar[node_type](x).clamp(-10.0, 10.0)  # exp() cannot overflow.
if self.training:
    out[node_type] = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
else:
    out[node_type] = mu
term = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1).sum(-1)
kl = kl + term.mean()
```

**Added edges that never look ahead.** `KNNEdges` links each node to its most similar
nodes by cosine similarity, computed in chunks so memory stays at chunk size × number of
nodes. Before the top-*k*, every candidate that would break the rules is masked out: the
node itself, any node from a later time, and any node from another prediction's subgraph:

```python
sim = x[start:end] @ x.t()                       # Similarity to every node.
sim[target - start, target] = float('-inf')      # No self-loops.
newer = node_time.view(1, -1) > node_time[start:end].view(-1, 1)
sim.masked_fill_(newer, float('-inf'))           # No source newer than its target.
other = group.view(1, -1) != group[start:end].view(-1, 1)
sim.masked_fill_(other, float('-inf'))           # Same sampled subgraph only.
value, index = sim.topk(k, dim=1)
```

Here `group` is the batch vector `NeighborLoader` gives every node (which seed's subgraph
it was sampled for), and `node_time` is that seed's prediction time. The choice of
neighbours carries no gradient; the edges' own switch decides whether they are used.

Design choices:
- **Added edges respect time.** They are built per batch, inside each prediction's own
  sampled subgraph, so they only connect rows from before that prediction's date.
- **Closed means skipped.** A switched-off edge type is not computed at all, so pruning
  saves compute.
- **Off means baseline.** With every flag off, `StructuralOptimizer` is exactly the
  GraphSAGE baseline, and a test checks this.

Tests: `test/contrib` 92 passed, 11 skipped; experiment tests 61 passed. The full model is
also tested with `GATConv` and `GraphConv` as the convolution, and on a GPU (NVIDIA L4:
94 passed, with the device test on `cuda:0`).

## 4. Results

Test ROC-AUC on the full-history test (Section 7), mean ± std over 3 seeds unless marked.
For rel-f1 we used the settings saved in the authors' released models (1 GNN layer, hidden
size 64, 16 neighbours, learning rate 3e-3); rel-trial has no released model, so we used
2 layers and the paper's penalties. We ran rel-f1 twice: on a CPU during development, and
again on a GPU (NVIDIA L4) with the final code of the PR.

| Task | Structural optimizer | GraphSAGE baseline | Released model | Paper |
|---|---|---|---|---|
| rel-f1 driver-top3 (top-3 finish next month), CPU | 90.99 ± 0.44 | 90.02 ± 0.72 | 90.33 | 86.82 |
| rel-f1 driver-top3, GPU, final code | 90.03 ± 0.98 | 90.04 ± 0.87 | | |
| rel-f1 driver-dnf (retirement next month), CPU | **81.44 ± 0.30** | 80.10 ± 0.41 | 80.41 | 78.21 |
| rel-f1 driver-dnf, GPU, final code | **81.25 ± 0.66** | 80.29 ± 0.69 | | |
| rel-trial study-outcome (trial success), 1 seed | 68.15 | 68.29 | – | 72.35 |

- **The baseline reproduces** between the two runs (within 0.2), and on rel-f1 both models
  reach the released models' scores.
- **On driver-dnf, the structural optimizer is ahead in all 6 seeds** (+1.3 on CPU, +1.0
  on GPU).
- **On driver-top3, the result depends on the seed.** Three of the six seeds pruned the
  graph, like the released model (only the results, standings and qualifying tables, no
  added edges), and scored 91.1 to 91.4; the other three kept everything and scored 89.4
  to 90.5. Section 5 explains why.
- **On rel-trial, it is level with the baseline**, with settings not tuned for that task.

Getting here taught two lessons. First, the training settings matter more than any
addition: one GNN layer instead of two moved our driver-top3 baseline from 82.5 to 87.9,
because a driver's recent results are one hop away. Second, small implementation details,
of the kind a paper's text cannot cover in full, decided whether the method learned at all
(Section 6). All runs, including the earlier ones, are listed in
`experiments/results/README.md`.

## 5. Where each addition helps, and why

To find which part of the structural optimizer is responsible, we added one part at a
time to the baseline (rel-f1, released settings, 3 seeds each). As a control, we added
standard dropout to the embeddings with p = 0.08, which matches the random scaling of the
channel switches at the start of training (a relative spread of 0.30).

| Test ROC-AUC, 3 seeds (CPU runs) | driver-top3 | driver-dnf |
|---|---|---|
| GraphSAGE baseline | 90.02 ± 0.72 | 80.10 ± 0.41 |
| + standard dropout | 90.03 ± 0.63 | 80.65 ± 0.86 |
| + channel switches only | 90.43 ± 0.14 | 80.68 ± 1.63 |
| + table switches only | 89.39 ± 0.81 | 81.05 ± 0.96 |
| + bottleneck only | 89.95 ± 0.69 | **82.08 ± 0.20** |
| + added edges only | 90.12 ± 0.37 | 80.44 ± 0.86 |
| Full structural optimizer | **90.99 ± 0.44** | 81.44 ± 0.30 |

**It is not generic regularization.** Matched dropout gives nothing on driver-top3 and an
inconsistent +0.6 on driver-dnf.

**On driver-top3, pruning helps when it happens.** Over the six runs (CPU and GPU), the
three seeds that kept just the results, standings and qualifying tables, and no added
edges, scored 91.08, 91.39 and 91.15; the three that kept everything scored 90.52, 89.35
and 89.60. A top-3 finish depends on recent form, which sits in those three tables, so
dropping the rest removes noise: the paper's "information overload" at work. Whether a
seed prunes depends on which epoch scores best on validation: the pruned runs peaked late
(epochs 24, 26 and 47), the others early (epochs 2, 4 and 5), before the switches had
moved. Only the combination prunes; table switches alone never did. The reason is how
little the switches move:

- A switch starts at probability 0.88 (logit 2), and Adam moves its logit by at most about
  the learning rate per step. A driver-top3 run is only 300 steps (6 per epoch), so a
  switch can lose only a few hundredths.
- Pruning therefore comes from the test-time cut-off search: a cut-off such as 0.86 falls
  in the small gap the penalty opened and closes the switches below it (Figure 2).

![Figure 2](figures/fig2_switches.png)
*Figure 2. Every switch over one training run on driver-top3 (300 steps). The grey lines
are the six test-time cut-offs the search tries; the switches never leave a narrow band.*

**On driver-dnf, the gain comes from the bottleneck:** +2.0, with every seed between 81.9
and 82.3, the only large and consistent effect. Retiring from a race is largely random, so
the signal is weak and spread out, and 11,411 training rows are easy to overfit.
Compressing every embedding toward a simple prior removes detail the target cannot
support. We measured what the trained bottleneck keeps, per table, on the validation rows
(medians; `experiments/benchmarks/bottleneck_stats.py`), for our model and for the
authors' released one:

| Table | Signal / noise \|μ\|/σ, ours | Released model |
|---|---|---|
| results | **0.20** | 0.18 |
| drivers | 0.12 | 0.21 |
| standings | 0.11 | 0.13 |
| qualifying | **0.07** | 0.09 |

During training each channel is mostly noise (σ ≈ 2, against |μ| ≈ 0.1–0.3); at test
time z = μ and the noise is off. Like dropout, this stops the model memorizing a noisy
target. Both models keep the most of *results*, which holds past finishing statuses, and
the least of *qualifying*.

**On rel-trial the same bottleneck hurt.** Its KL term is summed over every table and
channel: 9 tables × 64 channels on rel-f1, but 15 × 128 on rel-trial, so the same β
compresses rel-trial about 3× harder and drowns its weak signal. Averaging the KL instead
would let one β carry over between databases (untested).

**Added edges never helped (+0.1, +0.3), and here they cannot.** A prediction's subgraph
contains one driver, so KNN and behavioural edges have nothing to link; with one layer,
temporal and two-hop edges never reach the driver. The paper's answer to semantic
fragmentation needs tasks where many entities of one type meet in a subgraph, such as
users who share events or friends.

## 6. rel-trial: what it took to make the method learn

With the settings from driver-top3, the structural optimizer at first did not learn on
rel-trial (59.1 on test, against the baseline's 66.6). Each addition slowed training on
its own; what they share is noise during training, which a strong signal (rel-f1)
survives and a weak one (rel-trial) does not.

Our first version, written from the paper's text, differed from the authors' public code
in five details. Aligning them is what made the method learn:

| | Authors' code | Our first version | Now |
|---|---|---|---|
| Bottleneck noise at the start | 0.37 for every row | ≈ 1.0, row-dependent | as theirs |
| Switch temperature | 2.0, lowered during training | fixed at 2/3 | schedule as theirs |
| KNN and behavioural edges | within a prediction's subgraph | also across subgraphs (never later ones) | as theirs |
| Feature statistics | rows before the first training date | all rows | as theirs |
| Column switches | per embedding channel | per database column | per channel |

After the fixes, with the bottleneck off for this task (as in 5 of the authors' 9 released
models):

| study-outcome, 2 layers, seed 0 | Validation | Test |
|---|---|---|
| GraphSAGE baseline | 65.87 | 68.29 |
| Structural optimizer, per-channel switches | 66.65 | 68.15 |
| Structural optimizer, per-column switches | 63.27 | 65.85 |

The method now trains normally and is level with the baseline. Per-channel switches act
like a learned dropout on the embedding, while per-column switches rescale the encoder's
inputs every batch and train worse; per-channel is our default, at the cost of no longer
saying which database columns matter. One difference we kept: two-hop shortcuts exclude
round trips A → B → A, which through one foreign key mostly return to the same row.

## 7. The test setup is the main assumption

All our numbers use the authors' test setup, the full-history test. RelBench's standard
cutoff test differs:

- Test predictions are monthly, from 2010-03 to 2013-03, the same 42 drivers about 17
  times each. Under the full-history test, a 2012 prediction sees every race before 2012;
  under the RelBench cutoff test, only rows before 2010 (Figure 3).
- No prediction sees its own answer: we checked that no sampled row and no added edge comes
  from after a prediction's own date.
- Later predictions do see earlier test periods' results, and recent form is exactly the
  signal that matters. The two setups answer different questions: the full-history test
  asks how well a model does when it is kept up to date with all past data, the RelBench
  cutoff test how well it does when frozen at one date. Scores from one are not comparable
  with the other: the released driver-top3 model scores 90.33 on the full-history test and
  83.98 under the cutoff.

![Figure 3](figures/fig3_test_setups.png)
*Figure 3. Three of one driver's 30 monthly test predictions, and the rows each may read
under the two test setups.*

## 8. Takeaways

1. With the authors' settings, our PyG implementation reaches the released models' scores
   on both rel-f1 tasks, and on driver-top3 prunes the same way in half the seeds.
2. Implementation details matter: on rel-trial, five of them decided whether the method
   learned at all.
3. Each part helps on a different kind of task: the bottleneck when the target is noisy
   and spread out (driver-dnf, every seed), the switches when the signal sits in a few
   tables, but only in the runs where they actually prune. Neither is generic
   regularization.
4. Added edges need tasks where many entities of one type share a subgraph; on driver and
   trial tasks they add nothing.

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
