# Learning the Graph for Relational Deep Learning, in PyG

*Harshal Kulkarni, CS224W project. Code:
[PyG pull request #10950](https://github.com/pyg-team/pytorch_geometric/pull/10950),
[experiments](https://github.com/HARSHALK2598/cs224w-structural-optimizer).*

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

The *GraphSAGE baseline*, RelBench's standard GNN, which learns nothing about the graph,
has three steps: encode each row's columns into a vector, run
message passing over the database graph, and predict with an MLP. The structural
optimizer keeps all three and inserts its additions between them. For one row of a
table, in order:

1. **Encode the row.** Its columns and a time encoding become a vector *h* of size *d*.
2. **Channel switches.** Each of the *d* channels of *h* is multiplied by its own switch
   between 0 and 1. During training this acts as a learned dropout; at test time, a channel
   whose switch ends below a cut-off is removed. The paper describes them as column-level
   switches; its code, and our default, put them on embedding channels (Section 3).
3. **Table switch.** All of *h* is multiplied by one switch per table, so a closed switch
   drops every row of that table at once.
4. **Bottleneck.** A variational information bottleneck replaces *h* with a noisy,
   compressed vector *z = μ(h) + σ(h)·ε*, where *ε* is random noise; at test time,
   *z = μ(h)*. Only information the task needs survives.
5. **Message passing** over the database's own edges plus the added edges. Each added edge
   type has its own on/off switch.
6. **Prediction.** An MLP turns the final embedding into the prediction.

The added edges of step 5 are built for each batch from four templates. *Temporal* edges
link each record to the same entity's previous *m* records. *Two-hop shortcuts* turn
A → B → C into a direct A → C edge. *KNN* edges link each driver to its *n* most similar
drivers. *Behavioural* edges link drivers whose linked rows look alike.

**How the switches work.** Each switch is a Hard-Concrete gate (Louizos et al.): a learned
logit, sampled during training so it stays differentiable. At test time a switch is open
if *sigmoid(logit) > threshold*. The paper's code tries six thresholds from 0.5 to 0.9 and
keeps the one that scores best on validation.

**The loss** adds a penalty on the expected number of open switches, and the bottleneck's
KL divergence, which pulls every *z* toward pure noise, *N(0, 1)*:

```
loss = task loss + λ · E[number of open switches] + β · KL
KL = Σ_tables mean_rows Σ_channels KL(N(μ, σ²) ‖ N(0, 1))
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
from torch_geometric.contrib.nn.models import (
    KNNEdges, StructuralOptimizer, TwoHopEdges)
from torch_geometric.contrib.transforms import TemporalContinuity
from torch_geometric.contrib.utils import from_relbench

# The database graph, plus temporal edges (prefixed 'next_'):
data = TemporalContinuity()(from_relbench(dataset.get_db()))
types = data.edge_types
schema = [et for et in types if not et[1].startswith('next_')]
temporal = [et for et in types if et[1].startswith('next_')]

model = StructuralOptimizer(
    data.node_types, schema, channels=64, out_channels=1,
    gated_tables=[nt for nt in data.node_types if nt != 'drivers'],
    templates=[KNNEdges('drivers', k=5),
               *TwoHopEdges.instances(schema)],
    injected_edge_types=temporal, template_gates=True, vib=True,
    lambda_table=1e-3, lambda_template=1e-3, beta_vib=1e-3)

# In the training loop, on a NeighborLoader batch:
pred = model(x_dict, batch.edge_index_dict, 'drivers',
             batch.batch_dict, batch['drivers'].seed_time,
             num_targets)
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
    u = torch.rand(self.num_gates).clamp(eps, 1. - eps)  # Noise.
    s = (u.log() - (-u).log1p() + self.logit) / self.temperature
    s = s.sigmoid()
    return (s * (self.zeta - self.gamma) + self.gamma).clamp(0., 1.)

# The expected number of open switches (differentiable):
def l0_penalty(self):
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
# Clamped so that exp() cannot overflow:
logvar = self.logvar[node_type](x).clamp(-10.0, 10.0)
if self.training:  # z = mu + sigma * eps
    std = (0.5 * logvar).exp()
    out[node_type] = mu + std * torch.randn_like(mu)
else:  # Test time: z = mu
    out[node_type] = mu
term = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1).sum(-1)
kl = kl + term.mean()
```

**Added edges that never look ahead.** `KNNEdges` links each node to its most similar
nodes by cosine similarity, computed in chunks so memory stays at chunk size × number of
nodes. Before the top-*k*, every candidate that would break the rules is masked out: the
node itself, any node from a later time, and any node from another prediction's subgraph:

```python
sim = x[start:end] @ x.t()  # Similarity to every node.
sim[target - start, target] = float('-inf')  # No self-loops.
# No source newer than its target:
newer = node_time.view(1, -1) > node_time[start:end].view(-1, 1)
sim.masked_fill_(newer, float('-inf'))
# Only nodes of the same sampled subgraph:
other = group.view(1, -1) != group[start:end].view(-1, 1)
sim.masked_fill_(other, float('-inf'))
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

**Matching the authors' code.** Our first version, written from the paper's text alone,
missed implementation details the paper does not spell out, such as how much noise the
bottleneck starts with and how the switches' temperature changes during training. On one
of the databases we tried, training stalled until we aligned these with the authors'
public code. The PR follows the authors' code throughout.

**Testing.** `test/contrib` covers every module (92 tests), including the full model with
`GATConv` and `GraphConv`, and passes on CPU and on a GPU (NVIDIA L4).

## 4. Results

*Note:* all numbers are test ROC-AUC on the paper's *full-history test*, where a prediction
at time *t* may use every earlier row (Section 5 compares it with RelBench's standard
test).

**Does our implementation match the authors'?** We trained it with the settings saved in
the authors' released models: 6 seeds on rel-f1, 1 seed on the larger rel-stack.

| Task | Structural optimizer | GraphSAGE baseline | Released model |
|---|---|---|---|
| rel-f1 driver-top3 (top-3 finish next month) | 90.51 ± 0.86 | 90.03 ± 0.71 | 90.33 |
| rel-f1 driver-dnf (retirement next month) | **81.34 ± 0.47** | 80.20 ± 0.52 | 80.41 |
| rel-stack user-engagement (user active next quarter) | 90.43 | 90.55 | 90.48 |

Yes: on all three tasks, our structural optimizer reaches the released model's score. The
paper reports 86.82, 78.21 and 91.62 for these tasks; the released models, run with the
authors' own code, score as above, and we compare against them because they are what we
can run and reproduce exactly. Our other runs, including rel-trial, are listed in the
repo's `experiments/results/README.md`.

**Which part helps?** We added one part at a time to the baseline on rel-f1, plus a
control: standard dropout of the same strength as the switches' noise.

| rel-f1, first 3 of the 6 seeds | driver-top3 | driver-dnf |
|---|---|---|
| GraphSAGE baseline | 90.02 ± 0.72 | 80.10 ± 0.41 |
| + standard dropout (control) | 90.03 ± 0.63 | 80.65 ± 0.86 |
| + channel switches only | 90.43 ± 0.14 | 80.68 ± 1.63 |
| + table switches only | 89.39 ± 0.81 | 81.05 ± 0.96 |
| + bottleneck only | 89.95 ± 0.69 | **82.08 ± 0.20** |
| + added edges only | 90.12 ± 0.37 | 80.44 ± 0.86 |
| Full structural optimizer | **90.99 ± 0.44** | 81.44 ± 0.30 |

- **The bottleneck helps when the target is noisy.** On driver-dnf it adds 2.0 on its
  own, and the full model is ahead of the baseline in every seed. Retiring from a race is
  largely random and there are only 11,411 training rows, so compressing each embedding
  keeps the model from memorizing noise.
- **The switches help when the signal sits in a few tables, if training runs long
  enough.** On driver-top3, the switches of the results, standings and qualifying tables
  rise while every other switch falls (Figure 2). Runs that kept only those three tables,
  as the released model does, scored 91.1 to 91.4; runs that kept everything scored 89.4
  to 90.5. The switches separate only after about 15 epochs, so a run whose best
  validation score comes earlier keeps everything; this happened in half the seeds.
- **The added edges did not help.** On rel-f1, each prediction's subgraph holds a single
  driver, so there is nothing to link. On rel-stack they can reach the user, but with
  every switch open, our model and the released model both ended level with the
  baseline.
- **It is not generic regularization.** The dropout control gives nothing on
  driver-top3 and only an inconsistent gain on driver-dnf.

![Figure 2](figures/fig2_switches.png)
*Figure 2. Every switch over one training run on driver-top3 (released settings, seed 0).
The switches of the three tables a top-3 finish depends on rise; all others fall. Once they
separate, after about 15 epochs, a cut-off such as 0.86 keeps only those three tables.*

## 5. The test setup is the main assumption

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

## 6. Takeaways

1. **The PyG implementation is faithful.** On every task we tested that has a released
   model (rel-f1 driver-top3 and driver-dnf, rel-stack user-engagement), it matches the
   authors' released model.
2. **Each part helps on its own kind of task.** The bottleneck helps when the target is
   noisy (driver-dnf); the switches help when the signal sits in a few tables
   (driver-top3), in the runs where they prune.
3. **Added edges need the right task.** They did not improve any task we tested; they
   need predictions whose subgraphs hold many related entities of the same type.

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
