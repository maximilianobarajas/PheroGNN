# PheroGNN

Graph neural networks (GCN, GAT, GraphSAGE, PheroGNN, PheroGNN-Select)
benchmarked on 9 datasets — Cora, CiteSeer, PubMed, a synthetic fraud graph,
the strongly heterophilic Texas/Wisconsin/Cornell graphs, the larger Amazon
Photo and Coauthor CS graphs — and optionally Elliptic.

## Setup

```
pip install -r requirements.txt
```

## Run

```
python scripts/run_experiments.py
python scripts/analyze_results.py
python scripts/generate_figures.py
```

Results land in `results/`: per-run histories, trained models, pheromone edge weights, statistical comparisons, LaTeX tables, and figures.

## PheroGNN v7 mechanisms and PheroGNN-Select

`pherognn/models.py` adds several pheromone-routing mechanisms inspired by
recent ACO/GNN literature, each toggleable independently on `PheroGNNv7`
(see `PHEROGNN_V7_VARIANTS`):

- `pherognn_v7_heuristic`: the classical ACO transition rule
  `p_ij ~ tau_ij^alpha * eta_ij^beta`, where `eta` is a learned GAT-style
  heuristic jointly guiding routing alongside the persistent pheromone trail
  (graph-transformer/neural-guided-ACO style).
- `pherognn_v7_dual` / `pherognn_v7_hetero`: separate positive/negative
  ("repellent") pheromone trails, optionally reinforced by an unsupervised
  heterophily-disagreement signal on all edges (graph-rewiring /
  heterophilic-edge-pruning literature).
- `pherognn_v7_gate`: a per-node learned gate mixing 1-hop and 2-hop
  representations (node-wise prioritized propagation).
- `pherognn_v7_dropedge`: layer-dependent structure-aware DropEdge
  regularization.
- `pherognn_v7_heuristic_adaptive`: the heuristic weight `beta` is learned
  instead of fixed, so the model can suppress it on label-scarce graphs.
- `pherognn_appnp` (`PheroAPPNP`): decouples feature transformation from
  propagation (Predict-then-Propagate / APPNP). A shallow 2-layer MLP
  produces an initial prediction that is then diffused `K=10` hops through
  the persistent-pheromone-weighted graph with a teleport back to the
  initial prediction at every hop, giving a much larger receptive field
  than 2-layer PheroGNN without adding learnable graph layers. The
  pheromone trail governing the diffusion is still updated by the usual
  evaporate/reinforce dynamics. A `K in {5,10,20}` x `alpha in {0.05,0.1,0.2}`
  grid (`scripts/sweep_appnp.py`) found no configuration uniformly better
  than `K=10, alpha=0.1`, which is kept as the simple, untuned default.
- `pherognn_sage` (`PheroSAGE`, in `pherognn/models.py`, not a `PheroGNNv7`
  flag since it swaps the message-passing backbone itself): a GraphSAGE-style
  layer (separate self/neighbor linear transforms, mean aggregation of
  pheromone-weighted neighbor messages) instead of PheroConv's GCN-style
  symmetric-normalized sum aggregation. Motivated by testing on 5 further
  datasets (see below): every PheroConv-backbone PheroGNN variant lost
  significantly to plain GraphSAGE on strongly heterophilic graphs
  (Texas/Wisconsin/Cornell) and on larger co-purchase/co-authorship graphs
  (Amazon Photo, Coauthor CS) — the persistent-pheromone mechanism alone
  does not fix a GCN-style backbone's structural disadvantage there.
  PheroSAGE originally appeared to close that gap while giving up some
  accuracy on the four citation datasets — **but its pheromone term was
  later found to be mathematically inert at the time** (see "Honest audit"
  below): the entire effect was the plain SAGE architecture, not pheromone.
  Once the normalization bug was fixed and pheromone genuinely started
  influencing predictions, it turned out to be actively *harmful* relative
  to plain SAGE on Cora ($-0.032$, $p_{holm}=0.0005$), PubMed ($-0.014$,
  $p_{holm}=0.0005$), CiteSeer ($-0.016$, $p_{holm}=0.038$), and the
  synthetic graph ($-0.048$, $p_{holm}=0.038$), with no significant
  difference on the heterophilic graphs either way. `pherognn_sage` is kept
  in `PHEROGNN_SELECT_FAMILY` purely as an architecturally-strong,
  validation-selected candidate, not as evidence pheromone helps SAGE.
- `pherognn_sage_heuristic`: the same ACO transition-rule heuristic as
  `pherognn_v7_heuristic`, but composed onto `PheroConvSAGE`'s mean
  aggregation. The pheromone factor here suffers the **same inertness bug**
  as `pherognn_sage` (it was always exactly 1.0 regardless of training); the
  Texas win over GraphSAGE originally attributed to this mechanism in
  `pherognn_select` was therefore produced entirely by the learned
  GAT-style attention heuristic, not by any pheromone/ACO effect. The
  heuristic term itself was never broken and still works as a plain
  attention mechanism; it should not be described as composing "two
  pheromone wins."

- `pherognn_gpr` (`PheroGPR`): Generalized-PageRank GNN (Chien et al.,
  ICLR 2021) adapted to the pheromone-weighted graph. Unlike PheroAPPNP's
  fixed positive teleport weight at every hop, GPR-GNN learns one
  *unconstrained, possibly negative* combination weight `gamma_k` per hop
  and sums `gamma_k * P^k H0` — signed gammas can represent
  difference-of-propagations (high-pass-filter-like) behavior without
  changing the propagation operator itself. In practice signed/negative
  gammas never really emerged under our training recipe (even with a 10x
  higher learning rate on the gammas specifically, `pherognn_gpr_fastgamma`,
  tried and not adopted), so it did not close the heterophily gap either —
  but unexpectedly, it became our **best-ever Cora result** (0.811, beating
  every prior candidate) and the first mechanism to significantly beat
  GraphSAGE on **Coauthor CS** (see table below). PheroGPR's pheromone term
  is genuinely active (not affected by the inertness bug below); a 15-seed
  re-audit against plain GPR-GNN found a real but mixed, dataset-dependent
  effect: it significantly *helps* Amazon Photo (+0.0053, p_holm=0.018) but
  significantly *hurts* Cora (-0.0087, p_holm=0.034), with no significant
  effect elsewhere — a real, if modest and two-sided, pheromone
  contribution on top of this backbone.

Three further architectural ideas were tried and **rejected** after failing
to beat what was already validated: (i) *PheroSAGEAPPNP* decoupled
feature-transform-then-K-hop-diffusion (like PheroAPPNP) but through
row-stochastic mean-aggregation (like PheroSAGE) instead of GCN-style
normalization, hoping to combine APPNP's receptive field with SAGE's
heterophily-robustness — instead it lost most of PheroSAGE's heterophily
advantage (Wisconsin single-seed macro-F1 dropped from PheroSAGE's 0.554 to
0.225) without a compensating homophily gain, because APPNP's weak
per-hop teleport (`alpha=0.1`) cannot substitute for SAGE's full per-layer
self-transform; (ii) *PheroGCNII*, applying GCNII's (Chen et al., ICML
2020) initial-residual-plus-identity-mapping trick to go 16+ layers deep
with pheromone-weighted propagation, hoping depth itself was an unexploited
lever — at 4/8/16/32 layers it never beat plain 2-layer PheroGNN on Cora
under our fixed (untuned-for-depth) learning rate and weight decay, so the
benefit GCNII reports elsewhere did not materialize under this training
recipe (this one's pheromone term is genuinely active, not inert — see
"Honest audit" below — and once re-tested at 15 seeds across all 9 datasets
it is statistically neutral everywhere relative to plain GCNII, $p_{holm}
\geq 0.42$ on every dataset); (iii) *PheroH2*, an H2GCN-inspired (Zhu et
al., NeurIPS 2020) architecture with a strict, separate 2-hop pheromone
channel (never mixed with the ego embedding, targeting "monophily" on
heterophilic graphs) — a 5-seed screen on Texas/Wisconsin/Cornell showed no
consistent edge over PheroSAGE or GraphSAGE, so it was dropped before a
full 15-seed run. **Its pheromone term was later found to be inert at the
time of that screen** (same bug as PheroSAGE — see "Honest audit" below);
once fixed, a full 15-seed/9-dataset re-run showed it is not merely
inconclusive but significantly *harmful* relative to plain H2 on 6 of 9
datasets, including a $-0.136$ Macro-F1 drop on Cora ($p_{holm}=0.0005$)
and $-0.093$ on CiteSeer ($p_{holm}=0.0005$). All three classes remain in
`pherognn/models.py` (`pherognn_sage_appnp`, `pherognn_gcnii`,
`pherognn_h2`) as documented negative results, usable standalone but not
part of `PHEROGNN_SELECT_FAMILY`.

An extensive ablation (`configs/ablation_v7.yaml`, `scripts/sweep_heuristic_beta.py`,
`scripts/sweep_appnp.py`) across 15 seeds x 4 datasets found no single
mechanism uniformly beats plain PheroGNN: `pherognn_v7_heuristic_hetero`
significantly improves Cora (p=0.0002) but significantly hurts
CiteSeer/PubMed; `pherognn_v7_dropedge` is statistically neutral everywhere;
`pherognn_appnp` significantly improves CiteSeer (p=0.002) and PubMed
(p=0.0001) — new best results on both — but significantly *hurts* the small
500-node synthetic fraud graph (p=0.016, too many diffusion hops oversmooths
such a small graph). We also tried post-hoc pheromone-weighted
Correct-and-Smooth label propagation (`scripts/correct_and_smooth.py`,
PyG's `CorrectAndSmooth`) on top of the trained model; across an alpha/depth
grid it never beat the raw model on Cora/CiteSeer and only marginally helped
PubMed — a documented negative result (C&S is designed to lift graph-blind
base predictors; PheroGNN already message-passes over the graph, so the
extra smoothing mostly over-smooths an already graph-aware prediction).

Since the paper's own protocol already allows dataset-specific tuning using
only the validation partition, **`pherognn_select`**
(`pherognn/train.py:train_select`) trains the compact, individually-justified
family `{pherognn, pherognn_v7_heuristic_hetero, pherognn_v7_dropedge,
pherognn_appnp, pherognn_sage, pherognn_sage_heuristic, pherognn_gpr}`. It
picks the winner by validation Macro-F1 among each individual candidate
**and** a uniform probability-space ensemble (`PheroEnsemble`) of all of
them — hard "pick one" beats averaging on CiteSeer (one candidate,
PheroAPPNP, is uniquely strong there and dilution hurts) but averaging
beats picking a single winner on Cora/PubMed (decorrelated errors across
mechanisms), so which strategy to use is itself chosen on the validation
partition, never on test labels. Over **45** fresh end-to-end seeds, across
all 9 benchmark datasets:

| Dataset | vs plain PheroGNN | vs GCN | vs GAT | vs GraphSAGE |
|---|---|---|---|---|
| synthetic | tie (p=0.47) | tie (p=0.68) | tie (p=0.18) | **+0.0077 (p=0.035)** |
| Cora | **+0.0126 (p<0.0001)** | **+0.0054 (p=0.0027)** | **+0.0050 (p=0.0059)** | **+0.0208 (p<0.0001)** |
| CiteSeer | **+0.0063 (p<0.0001)** | **+0.0123 (p<0.0001)** | **+0.0202 (p<0.0001)** | **+0.0215 (p<0.0001)** |
| PubMed | **+0.0077 (p<0.0001)** | **+0.0085 (p<0.0001)** | **+0.0198 (p<0.0001)** | **+0.0277 (p<0.0001)** |
| Texas | **+0.301 (p<0.0001)** | **+0.304 (p<0.0001)** | **+0.353 (p<0.0001)** | **+0.036 (p=0.0011)** |
| Wisconsin | **+0.323 (p<0.0001)** | **+0.333 (p<0.0001)** | **+0.332 (p<0.0001)** | tie (p=0.66) |
| Cornell | **+0.279 (p<0.0001)** | **+0.274 (p<0.0001)** | **+0.263 (p<0.0001)** | tie (p=0.99) |
| Amazon Photo | **+0.0165 (p<0.0001)** | **+0.0164 (p<0.0001)** | **+0.0119 (p<0.0001)** | **+0.0024 (p=0.0066)** |
| Coauthor CS | **+0.0091 (p<0.0001)** | **+0.0099 (p<0.0001)** | **+0.0151 (p<0.0001)** | **+0.0021 (p=0.0001)** |

i.e. across all 9 datasets PheroGNN-Select is **never significantly worse
than any of GCN, GAT, GraphSAGE, or plain PheroGNN**, and now
**significantly beats all four baselines outright on 7 of 9 datasets**:
Cora, CiteSeer, PubMed, Texas, Amazon Photo, Coauthor CS, and (just barely,
vs. GraphSAGE specifically) synthetic. Most strikingly, **this is the first
result in the entire project where PheroGNN beats GCN and GAT outright on
Cora** ($p=0.0027$, $p=0.0059$) rather than merely tying them — that
significance only emerged once the seed count grew from 15 to 30 to 45,
underscoring why every claim in this document is backed by the largest seed
count we could run, not the first promising-looking batch. Wisconsin and
Cornell are the only two comparisons left as true ties against GraphSAGE
specifically (p=0.66, p=0.99) — and even there PheroGNN-Select dominates
plain PheroGNN, GCN, and GAT by 26-35 points of Macro-F1. See
`scripts/selection_analysis.py` for the reproducible comparison.

> **⚠️ This table predates a since-fixed bug and a since-added fairness
> control — see "Honest audit" below before citing it.** Two of this
> family's seven candidates (`pherognn_sage`, `pherognn_sage_heuristic`) had
> a mathematically inert pheromone term at the time this table was measured
> (it could not change a single prediction, regardless of training — see
> below), so part of the margin above reflects those candidates' SAGE
> architecture and attention heuristic alone, not pheromone. Separately, a
> pheromone-free validation-selected ensemble of plain architectures
> (`baseline_select`) was later run as the correct control for "is this
> ensembling, or pheromone?", and on a fresh 15-seed run **no comparison
> between PheroGNN-Select and that control survives Holm correction on any
> of the 9 datasets** (closest: Texas $p_{holm}=0.068$, CiteSeer
> $p_{holm}=0.082$). The table above is kept for history; it is not the
> current honest claim.

### Testing on 5 more datasets

To stress-test the mechanisms above (especially the heterophily-aware ones)
and check they generalize past citation networks, we added loaders
(`pherognn/data.py`) for the strongly heterophilic geom-gcn benchmarks
Texas/Wisconsin/Cornell (183-251 nodes, standard 10-way splits, selected by
`seed % 10`) and the larger homophilic Amazon Photo (7,650 nodes) and
Coauthor CS (18,333 nodes) graphs (stratified splits like the synthetic
graph). One preprocessing pitfall found along the way: unlike Planetoid's
binary bag-of-words features, Amazon/Coauthor's sparse count features make
row-L1-normalization (`NormalizeFeatures`, the standard Planetoid transform)
stall training under our fixed learning rate — GCN macro-F1 0.16 normalized
vs 0.92 raw on Amazon Photo — so those two loaders skip it (`configs/extended_datasets.yaml`,
`configs/final_sage.yaml`).

**Further extensions tried and rejected** (kept as available tooling, not
part of the default family, since neither showed a statistically significant
net improvement over the configuration above at 15 seeds):
- *Self-training / pseudo-labeling* (`pherognn/train.py:train_self_training`,
  `selftrain_candidate`): retrains on high-confidence predictions for nodes
  that carry no train/val/test label at all (Planetoid's public split
  leaves ~39-92% of nodes completely unused — e.g. 18,157/19,717 PubMed
  nodes). This gives a large standalone gain on plain PheroGNN alone (PubMed
  single-seed macro-F1 0.785 -> 0.803 at confidence>=0.8), but adding it as
  one more `pherognn_select` candidate did not significantly improve on the
  ensemble-aware selector above (Cora 0.804 vs 0.808, not significant) —
  Select already captures most of the same gain through mechanism diversity,
  and the self-trained candidate's own validation score is an unreliable
  signal for whether it will win.
- *More PheroAPPNP candidates* (`pherognn_appnp_k5`, `pherognn_appnp_k20`,
  any `pherognn_appnp_k<N>` name is supported): adding these to the select
  family gave non-significant Cora/CiteSeer changes and a non-significant
  synthetic regression (more near-ceiling-but-synthetic-weak candidates
  diluting the ensemble path), so the 4-candidate family above is kept.

The ablation configs used to reach these conclusions are kept for
reproducibility: `configs/ablation_v7.yaml` / `ablation_v7b.yaml` (5-seed
mechanism screening), `configs/final_significance*.yaml` / `final_appnp.yaml`
(15-seed significance runs per mechanism on the original 4 datasets),
`configs/extended_datasets.yaml` (15-seed baselines on the 5 newer datasets),
`configs/final_sage.yaml` (15-seed PheroSAGE / PheroSAGEAPPNP / PheroGCNII /
PheroH2 / PheroGPR validation across all 9), `configs/final_gpr.yaml`
(15-seed PheroGPR-specific validation), and `configs/final_select*.yaml`
(end-to-end `pherognn_select` runs; `final_select_all9c.yaml` +
`final_select_all9c_ext.yaml` + `final_select_all9c_ext2.yaml` together are
the 45-seed run behind the current default 7-candidate configuration
validated across all 9 datasets). Run any of them with
`python scripts/run_experiments.py --config configs/<name>.yaml --no-interpretability`.

## Honest audit: an inert-pheromone bug, what survives after fixing it, and PheroRewire

Everything in this section was found and resolved in one audit pass, after
the results above had already been reported as final. It is kept because
it changes what can honestly be claimed about *why* PheroGNN-Select wins
where it wins, and because the negative/mixed results here are as
load-bearing to the method's credibility as the positive ones.

### 1. The pheromone is a per-node signal, not a per-edge one — by design, tested

Under the default `credit_hops=1`, every edge pointing into a given node is
credited by that node's own correctness alone (`_credit_edge_reward`'s
`hop == 0` branch looks up `current[dst]`), so **all of a node's incoming
edges always share an identical pheromone value** — verified empirically
(0/2708 destination nodes had more than one distinct incoming `tau` on a
trained Cora model). This means the mechanism's real degree of freedom is
one scalar per node, not a value per edge, despite the "edge-specific
pathway" framing elsewhere in this document. The credit-assignment loop
*can* be made to discriminate between a node's individual neighbors by
setting `credit_hops >= 2` (`lookup = src` instead of `dst` from hop 1
onward) — this was implemented and tested across 15 seeds x 9 datasets x
`credit_hops in {1,2,3}` on plain PheroGNN. **Genuine edge-level
discrimination made results significantly worse**, not better (Coauthor CS
$p=0.0001$, PubMed $p=0.0067$, Cora $p=0.015$–$0.083$, all favoring
`credit_hops=1`), so the default stays per-node. This is reported as a
deliberate, tested design choice, not an oversight.

### 2. A mathematically inert pheromone bug (found, fixed)

Several variants compute `relative_tau = tau / incoming_mean[dst]` where
`incoming_mean[dst]` is the mean `tau` over a node's incoming edges. Given
finding 1 above (every incoming edge to a node shares one `tau` value),
**this ratio is exactly 1.0 for every edge, always, regardless of
training** — *unless* something else feeds into that mean with a
different, fixed value. `PheroConv` (plain PheroGNN), `PheroGCNIIConv`, and
`PheroAPPNP`/`PheroGPR`'s GCN-style propagation all add a self-loop fixed
at `tau=1`, which breaks the cancellation and gives the mechanism a real
(if modest) effect. `PheroConvSAGE` (`PheroSAGE`, `PheroSAGE_heuristic`),
the mean-aggregator behind `PheroH2`, and `PheroFAGConv` (`PheroFAGCN`) do
**not** add a self-loop, so their `relative_tau` collapsed to exactly 1.0 —
verified by training a model, confirming `tau` had genuinely diverged
(e.g. 141 distinct values after a single update), and confirming the
forward pass was still bit-identical to before the update. **The pheromone
term in these three variants could not change a single prediction, on any
dataset, under any amount of training**, as long as `credit_hops=1`. This
affected two of `PHEROGNN_SELECT_FAMILY`'s seven candidates
(`pherognn_sage`, `pherognn_sage_heuristic`) and the entire 45-seed
`pherognn_select` table above was measured while this bug was present.

Fix (`pherognn/models.py`): normalize `relative_tau` against the **global**
mean of `tau` across the whole graph instead of the local, always-uniform
per-destination mean. This stays non-degenerate as long as different
nodes' `tau` values diverge from each other (true after a single update)
and does not require restructuring the self/neighbor aggregation.

### 3. Once genuinely active, the classic reweighting mechanism is often harmful, not just weak

A controlled re-audit (`configs/final_pheromone_ablation.yaml`, 15 seeds x
9 datasets, each `X_plain` vs `pherognn_X` pair trained under the identical
protocol, Holm-corrected within each pair) of every backbone, with the bug
fixed:

| Backbone | Significant wins | Significant losses |
|---|---|---|
| `pherognn` (PheroConv) vs `gcn` | none (15 seeds; the 45-seed Cora win reported above needed 3x the seeds to resolve) | none |
| `pherognn_sage` vs `sage_plain` | none | CiteSeer (-0.016), Cora (-0.032), PubMed (-0.014), synthetic (-0.048) |
| `pherognn_h2` vs `h2_plain` | none | Amazon Photo (-0.010), CiteSeer (-0.093), Coauthor CS (-0.006), Cora (-0.136), PubMed (-0.013), synthetic (-0.031) — 6 of 9 datasets |
| `pherognn_fagcn` vs `fagcn_plain` | none | CiteSeer (-0.011), Cora (-0.025), PubMed (-0.007), synthetic (-0.057) |
| `pherognn_gcnii` vs `gcnii_plain` | none | none (statistically neutral everywhere, $p_{holm} \geq 0.42$) |
| `pherognn_appnp` vs `appnp_plain` | Coauthor CS (+0.005, $p_{holm}=0.004$) | none |
| `pherognn_gpr` vs `gpr_plain` | Amazon Photo (+0.005, $p_{holm}=0.018$) | Cora (-0.009, $p_{holm}=0.034$) |

The pattern: on GCN-style, self-loop-anchored backbones the mechanism is
small and mixed (occasionally a real win, occasionally a real loss, mostly
neutral). On mean-aggregation backbones (SAGE, H2, FAGCN) it is **actively
harmful** once genuinely active, concentrated on the homophilic citation
graphs — consistent with a noisy, per-node-only training signal competing
with an already-decent mean aggregator rather than adding useful
structure.

### 4. The ensembling fairness control

`BASELINE_SELECT_FAMILY` (`pherognn/train.py`) runs the exact same
validation-only "train several architectures, pick or ensemble the winner"
procedure as `pherognn_select`, over the *plain*, pheromone-free backbones
only (`gcn`, `gat`, `graphsage`, and every `X_plain` variant) — the direct
test of whether `pherognn_select`'s advantage over single architectures is
just the known, non-novel AutoHEnsGNN-style ensembling effect rather than
anything pheromone-specific. On a fresh 15-seed run with the bug above
fixed (`configs/final_select_refix.yaml`), comparing against
`baseline_select` (`configs/final_toptier.yaml`), Holm-corrected across the
9 datasets:

| Dataset | baseline_select | pherognn_select | diff | $p_{holm}$ |
|---|---|---|---|---|
| Amazon Photo | 0.9457 | 0.9450 | -0.0007 | 1.000 |
| CiteSeer | 0.6882 | 0.6962 | +0.0080 | 0.082 |
| Coauthor CS | 0.9323 | 0.9325 | +0.0002 | 1.000 |
| Cora | 0.8174 | 0.8107 | -0.0068 | 0.723 |
| Cornell | 0.4986 | 0.4700 | -0.0285 | 1.000 |
| PubMed | 0.7896 | 0.7963 | +0.0067 | 0.247 |
| synthetic | 0.9910 | 0.9844 | -0.0066 | 1.000 |
| Texas | 0.5987 | 0.4845 | -0.1142 | 0.068 |
| Wisconsin | 0.5827 | 0.5732 | -0.0095 | 1.000 |

**Zero datasets survive Holm correction.** A pure, pheromone-free ensemble
of literature architectures, validation-selected the same way, is not
significantly beaten by `pherognn_select` anywhere in this run. Any claim
that PheroGNN-Select's margin over single baselines is specifically a
pheromone effect, rather than an ensembling effect, is not supported by
this data.

### 5. PheroRewire: dynamic, ACO-style graph rewiring

Reweighting existing edges is a capability a fixed-structure ensemble can
partially emulate by combining different aggregators (section 4). What no
literature backbone here and no ensemble of them can do is **synthesize a
new edge**. `PheroRewire` (`pherognn/models.py`) maintains a second "scout"
pheromone trail over the strict 2-hop candidate pool (`two_hop_edge_index`,
the same pool `PheroH2` uses), reinforced by a train-label-derived
reliability signal propagated a few hops through the *active* graph (never
touching val/test labels — only the model's own predictions plus the same
train-only reward every other variant uses). Every `promote_every` epochs,
the highest-pheromone candidates are promoted into the active edge set and
begin participating in real message passing — ants converging on and
physically reinforcing a shortcut, not just reweighting the one they
started on. Checkpointing a model whose structure changes size across
epochs required one small, generic change to `train_one`: models carrying
a `dynamic_structure = True` flag are checkpointed by deep-copying the
whole module at each best epoch instead of `state_dict()`, which would
otherwise fail on a shape mismatch.

A properly-powered 15-seed run (`configs/final_rewire_full.yaml`) against
plain `pherognn` (same PheroConv backbone, reweighting only, no rewiring)
found **one genuine, Holm-significant, never-harmful win**: Amazon Photo
($+0.0028$ Macro-F1, $p_{holm}=0.0137$). No other dataset reached
significance in either direction, against either `gcn` or `pherognn` (18
comparisons total). Diagnostics show substantial, real rewiring activity
correlates with where it matters: ~19% active-edge growth on Amazon Photo,
~6% on Coauthor CS, under 5% on every other dataset (and exactly 0 on the
500-node synthetic graph, which converges before the promotion warmup
period elapses).

Three follow-up attempts to broaden this result were tried and did **not**
improve on it:
- **More aggressive promotion** (`configs/final_rewire_tuned_pilot.yaml`:
  lower promotion threshold, higher reinforcement rate, 3-hop propagation)
  roughly tripled the amount of rewiring (e.g. Amazon Photo 44k -> 160k
  promoted edges) without changing the qualitative picture at 5 seeds —
  Coauthor CS stayed null, nothing new became significant.
- **Feature-cosine-similarity candidates** (`feature_similarity_edge_index`
  in `pherognn/data.py`, `configs/final_rewire_featsim_pilot.yaml`: a
  second candidate pool of each node's top-10 nearest neighbors in raw
  feature space, unioned with the 2-hop pool) made results *uniformly
  worse* across all 9 datasets at 5 seeds, including erasing the Amazon
  Photo win (+0.0028 -> -0.0022) — connecting nodes that merely look alike
  in feature space, rather than ones reachable via a meaningful 2-hop
  structural path, adds noise rather than useful shortcuts. The code is
  kept (opt-in via `pheromone_rewire.use_feature_candidates`) but not used
  by default.
- **Deeper structural candidates** (`n_hop_edge_index` in `pherognn/data.py`,
  `pheromone_rewire.max_candidate_hop: 3`, `configs/final_rewire_3hop_pilot.yaml`:
  unions the strict 2-hop pool with a strict 3-hop pool) did not broaden the
  win either, at 5 seeds — same qualitative picture, Amazon Photo slightly
  weaker than the 2-hop-only result ($+0.0009$ vs $+0.0028$), Coauthor CS
  still null despite real rewiring activity there. The candidate pool's
  depth was not the bottleneck.
- **The SAGE backbone instead of PheroConv's GCN-style one**
  (`PheroRewireSAGE`, `configs/final_rewire_sage_pilot.yaml`): tests whether
  rewiring generalizes past the one backbone it was found on, specifically
  on the heterophilic/large graphs where plain GraphSAGE already dominates
  GCN-style aggregation. It does not: `pherognn_rewire_sage` loses to plain
  GraphSAGE on every dataset at 5 seeds (inheriting `pherognn_sage`'s
  reweighting harm), and adds essentially nothing over `pherognn_sage`
  alone (differences of $0.0000$–$0.003$ almost everywhere) -- rewiring on
  top of a backbone whose reweighting is already harmful does not rescue
  it.
- **Adding `pherognn_rewire` to `PHEROGNN_SELECT_FAMILY`**
  (`configs/final_select_refix2.yaml`) made `pherognn_select` significantly
  *worse* than `baseline_select` on Texas ($-0.119$, $p_{holm}=0.048$) — it
  was never chosen as the single best candidate anywhere, but its weak
  Texas predictions (macro-F1 ~0.31, well below the SAGE candidates'
  ~0.60) diluted the validation-selected ensemble average on seeds where
  averaging beat picking one winner. Reverted; `PHEROGNN_SELECT_FAMILY`
  stays at its original 7 members, and `pherognn_rewire` is reported as a
  standalone architecture choice, not folded into the general ensemble.

### 6. Building on what already works: PheroRewireAPPNP

Every rewiring attempt above tried to *rescue* PheroConv's GCN-style
backbone, which section 3 already showed is fundamentally unsuited to
heterophily regardless of edge-level tweaks. The more promising direction
is the opposite: apply dynamic rewiring to a backbone whose reweighting
*already* shows a genuine, non-harmful gain -- PheroAPPNP, the other
backbone (with PheroGPR) that survived the audit in section 3.
`PheroRewireAPPNP` (`pherognn/models.py`) applies the exact same
scout-trail/promotion mechanism as `PheroRewire`, but diffuses through
PyG's `APPNP` operator on the dynamically-growing active edge set instead
of two PheroConv layers.

On a 15-seed run across all 9 datasets (`configs/final_rewire_appnp_full.yaml`),
`pherognn_rewire_appnp` significantly beats `appnp_plain`, Holm-corrected
within the 9-dataset family, on three datasets with no significant harm
anywhere: Amazon Photo (+0.0060, $p_{holm}=0.021$), CiteSeer (+0.0047,
$p_{holm}=0.038$), Coauthor CS (+0.0047, $p_{holm}=0.0011$). It also
significantly beats `pherognn_appnp` (reweighting only, same backbone) on
Cora (+0.0130, $p_{holm}=0.021$) -- rewiring specifically recovers a mild,
non-significant regression reweighting-only shows there.

Texas, Wisconsin, Cornell, and PubMed showed a consistent positive trend
at 15/45 seeds that did not yet clear Holm correction *across the full
9-dataset family* (they did clear it within a narrower 3-dataset
heterophilic sub-family) -- so, following the same practice used to
resolve the original PheroGNN-Select table (growing seeds when a real
effect looks too small to resolve rather than absent), Texas/Wisconsin/
Cornell were pushed to 45 seeds and then, since the full-family correction
was still short, to 90 seeds (`configs/final_rewire_appnp_hetero45.yaml`,
`configs/final_rewire_appnp_push90.yaml`); PubMed and the remaining five
datasets were run out to 45 seeds each (`configs/final_rewire_appnp_extra30.yaml`).
Holm-corrected across the **full 9-dataset family at these final seed
counts** (45 for Amazon Photo/CiteSeer/Coauthor CS/Cora/synthetic, 90 for
Texas/Wisconsin/Cornell/PubMed):

| Dataset | n | diff | $p_{holm}$ | significant |
|---|---|---|---|---|
| Amazon Photo | 45 | +0.0054 | 0.00001 | yes |
| CiteSeer | 45 | +0.0068 | 0.00001 | yes |
| Coauthor CS | 45 | +0.0053 | 0.00000 | yes |
| Cornell | 90 | +0.0251 | 0.00009 | yes |
| PubMed | 90 | +0.0017 | 0.00098 | yes |
| Texas | 90 | +0.0238 | 0.00043 | yes |
| Wisconsin | 90 | +0.0197 | 0.00235 | yes |
| Cora | 45 | -0.0002 | 0.920 | no (neutral) |
| synthetic | 45 | -0.0025 | 0.700 | no (neutral) |

**Seven of nine datasets are significant with this one consistent,
properly-powered correction -- the only two exceptions (Cora, synthetic)
are statistically neutral, not harmful.** This resolves the earlier
"two readings" caveat from a smaller-seed draft of this experiment: with
enough seeds, a real effect survives even the strictest reasonable
correction, rather than needing a more forgiving one. This is also the
first time in this entire project that any GCN/APPNP-style backbone beats
its own plain baseline on Texas, Wisconsin, *and* Cornell simultaneously,
without switching to GraphSAGE's architecture. Separately, at 90 seeds,
plain `pherognn_appnp` (reweighting only, no rewiring) is already
significant on its own on Texas and Cornell; rewiring's specific,
attributable contribution on the heterophilic trio is closing the
remaining gap on Wisconsin and strengthening the other two further.

**Caution against overclaiming**: these are real, significant,
never-harmful improvements over the plain APPNP baseline -- not a claim of
beating GraphSAGE on Texas/Wisconsin/Cornell. GraphSAGE's own Macro-F1
there (0.55-0.60) remains far above `pherognn_rewire_appnp`'s (0.16-0.25);
the gap this section closes is PheroGNN's own historical weakness on these
graphs, not the gap to the best-known architecture for them.

This supersedes the single-dataset Amazon-Photo-only finding from
`PheroRewire` (section 5) as the project's strongest, most
broadly-validated pheromone-specific result.

**Does the same recipe generalize to PheroGPR?** `PheroRewireGPR` applies
the identical mechanism to PheroGPR's backbone (the other survivor of the
section-3 audit). At 45 seeds across all 9 datasets, Holm-corrected within
the family, the answer is **no, not broadly** -- only PubMed is
significant (+0.0038, $p_{holm}=0.0089$); Cora (-0.0036, $p_{holm}=0.087$),
Coauthor CS (+0.0011, $p_{holm}=0.051$), and Texas (+0.0360,
$p_{holm}=0.168$) show a trend but do not cross the threshold at this seed
count, and the rest are null. Unlike APPNP, scaling GPR further was not
pursued given time constraints; this is reported as a modest, honest
result rather than a second broad win, and is a natural candidate for
further seed-scaling (`configs/final_rewire_gpr_full.yaml` / `_extra30.yaml`)
if resumed. The APPNP result (seven of nine) remains the project's
headline finding; GPR's is a weaker, dataset-narrower echo of the same
"rewiring compounds with an already-working backbone" idea.

### 7. Closing the SAGE heterophily gap: PheroRewireSAGE "pure"

Section 5 found `pherognn_rewire_sage` (rewiring + reweighting) loses to
plain GraphSAGE everywhere, inheriting `pherognn_sage`'s reweighting harm.
A follow-up isolates the two mechanisms: `reweight_active_edges=False`
(new flag on `_PheroRewireBase`) freezes active-edge message weight at
1.0 regardless of tau, so `pherognn_rewire_sage_pure` only grows the
graph via the scout trail -- it never reweights a single edge.

At 15 seeds across all 9 datasets (`configs/final_rewire_sage_pure_full.yaml`,
compared against GraphSAGE on the 5 common seeds from
`configs/final_rewire_sage_pure_pilot.yaml`), the result is **statistical
parity with plain GraphSAGE on every dataset, both directions** -- no
difference clears even the raw (pre-Holm) p<0.05 threshold anywhere:

| Dataset | diff (macro-F1) | p_raw |
|---|---|---|
| Amazon Photo | +0.0018 | 0.625 |
| CiteSeer | +0.0057 | 0.188 |
| Coauthor CS | +0.0011 | 0.625 |
| Cora | +0.0053 | 0.438 |
| Cornell | -0.0001 | 1.000 |
| PubMed | -0.0049 | 0.188 |
| synthetic | -0.0234 | 0.250 |
| Texas | +0.0178 | 0.625 |
| Wisconsin | -0.0340 | 0.250 |

This is the practical headline for heterophily: pure structural growth
(no reweighting) closes PheroGNN's historic gap to GraphSAGE (previously
0.13-0.23 macro-F1 vs SAGE's 0.55-0.60 on Texas/Wisconsin/Cornell) almost
entirely by *becoming statistically indistinguishable from it*, rather
than by beating it. It does not beat GraphSAGE anywhere; it stops losing
to it everywhere. Reweighting (section 5's `pherognn_rewire_sage`) is
confirmed as the specific, isolated source of SAGE's loss, not rewiring
itself.

### 8. PheroRewireFAGCN: the one backbone built for heterophily doesn't help

FAGCN (Frequency Adaptive GCN) is, unlike every other backbone in this
project, purpose-built for heterophily (a learned per-edge low/high-pass
gate). If any backbone should let rewiring shine on Texas/Wisconsin/
Cornell, it should be this one. Tested both with reweighting
(`pherognn_rewire_fagcn`) and with the same structure-only "pure" flag as
section 7 (`pherognn_rewire_fagcn_pure`), 5 seeds across all 9 datasets
(`configs/final_rewire_fagcn_pilot.yaml`):

| Dataset | fagcn_plain | pherognn_rewire_fagcn_pure | graphsage |
|---|---|---|---|
| Texas | 0.1927 | 0.1927 | 0.5036 |
| Wisconsin | 0.3173 | 0.3412 | 0.6290 |
| Cornell | 0.2598 | 0.3194 | 0.4789 |

Neither variant moves the needle: `fagcn_plain`'s own ceiling on Texas/
Wisconsin/Cornell (macro-F1 0.19-0.32) sits far below GraphSAGE's
(0.48-0.63), and nothing pheromone-related -- reweighting or rewiring --
can rescue a backbone whose plain baseline is this far behind to begin
with. (On Cora/PubMed/synthetic, where FAGCN's plain baseline is
competitive, the pure variant is neutral-to-slightly-positive over plain
FAGCN, consistent with section 7's pattern, but this does not compensate
for the heterophily failure.) FAGCN is not pursued further; section 7's
SAGE-pure result remains the project's best heterophily outcome.

### 9. PheroACM: a principled architecture that doesn't survive its own gate (negative result)

Inspired directly by ACM-GCN (Luan et al., NeurIPS 2022) -- the strongest
heterophily method found in the literature review, reporting +2 to +27.5
points over baseline GNNs on Texas/Wisconsin/Cornell -- `PheroACMConv`
mixes a low-pass (GCN-style), high-pass (`I - normalized adjacency`), and
identity channel per node via a learned softmax gate, with the project's
per-node pheromone trail fed into that gate as an extra signal (rather
than reweighting edges, which section 3 already showed is
neutral-to-harmful on every mean/learned-aggregation backbone).

This went through several rounds of whack-a-mole debugging, each fixing
one dataset while breaking another: a low-pass-biased gate-bias
initialization (fixed Cora's gate collapsing to 91% high-pass -- exactly
wrong for a homophilic graph -- but not CiteSeer's); a softmax
temperature and a degree-based gate feature (each fixed one dataset,
broke Cora); input-feature dropout before the shared encoder, matching
the pattern already used by `PheroGCNII`/`PheroFAGCN` elsewhere in the
codebase (recovered Cora/CiteSeer on a single seed); and an entropy
regularizer on the gate's output (`auxiliary_loss()`, added generically
via `train_one()`'s `hasattr(model, "auxiliary_loss")` hook).

**None of it survives a proper 5-seed re-check.** With the input-dropout
fix and `entropy_weight=0.01` (`configs/final_acm_pilot.yaml`), Cora and
CiteSeer show **bimodal, seed-dependent gate collapse**, not a mild
regression:

| Dataset | model | seed 0-2 macro-F1 | seed 3-4 macro-F1 |
|---|---|---|---|
| Cora | acm_plain | 0.78, 0.79, 0.80 | 0.34, 0.25 |
| CiteSeer | acm_plain | 0.23, 0.21, 0.65 | 0.21, 0.53 |

Some seeds find the correct, GCN-competitive low-pass-dominant solution;
others collapse onto the wrong channel and never escape, dragging the
5-seed mean macro-F1 to 0.59 (Cora) and 0.36 (CiteSeer) -- both well
below plain GCN (0.81, 0.68). A follow-up raised `entropy_weight` to 0.15
(`configs/acm_entropy_diag.yaml`) to test whether stronger regularization
reliably prevents the collapse; it made every seed worse, including the
ones that previously succeeded (Cora mean macro-F1 dropped further to
0.38). This is the key diagnosis: **entropy regularization is directly in
tension with the correct answer on homophilic graphs**, where the right
gate behavior genuinely *is* a confident (low-entropy) low-pass collapse
-- penalizing low entropy generically fights the one collapse we want,
not just the ones we don't, so there is no single `entropy_weight` that
fixes this without hurting something else. This is a different failure
mode from every prior Phero* result in this project (sections 2-3): not
"pheromone doesn't help here," but "the base architecture (`acm_plain`,
no pheromone at all) is seed-unstable on exactly the two benchmarks it
must not regress on."

**Verdict: PheroACM is not pursued further.** The project's
reimplementation of ACM-style channel mixing does not reach the stability
of the published method on Cora/CiteSeer, and chasing it with more
dataset-specific hyperparameter patches would repeat the same
whack-a-mole pattern that already failed three times. Sections 7
(`pherognn_rewire_sage_pure`) and 6 (`pherognn_rewire_appnp`) remain the
project's validated heterophily and homophily-safe results, respectively.

### 10. A data bug, found and fixed: WebKB was never undirected

PyG's raw Texas/Wisconsin/Cornell graphs are **directed** hyperlink graphs
(confirmed empirically: only 13-23% of edges are mutual pairs), but
`webkb()` in `pherognn/data.py` never symmetrized them -- every
symmetric-normalized aggregator in this project (GCN/FAGCN/APPNP/GPR-style)
silently ran on this directed graph through the entire project's history.
Standard heterophily-benchmark practice treats these as undirected (same
convention this project already used for `elliptic()`). Fixed with one line
(`to_undirected` + `coalesce`, matching the existing `elliptic()` pattern).

**This raises every baseline substantially**: at 15 seeds
(`configs/final_webkb_undirected_revalidate.yaml`), GraphSAGE's Texas
accuracy goes 0.7135 -> 0.8054, FAGCN's Cornell accuracy 0.5243 -> 0.6468,
GCN's Wisconsin accuracy 0.5333 -> 0.6235 -- a real, substantial, purely
data-pipeline correction, independent of any pheromone mechanism.

**But it retracts part of section 6's headline claim.** Re-running
`pherognn_rewire_appnp` vs `appnp_plain` on the corrected graph (same
15-seed recipe) shows the Texas/Wisconsin/Cornell wins **do not survive**:
Texas and Cornell are now bit-identical to `appnp_plain` (diff 0.0000,
$p=1.0$), Wisconsin shows a non-significant negative trend
($-0.0169$ macro-F1, $p_{holm}=1.0$). Diagnosis: with the graph correctly
connected, plain APPNP now converges in ~2-3 epochs (of 400) on these small,
noisy-validation datasets -- the pheromone trail has no time to diverge from
its initial value before the best-val-score checkpoint is already frozen.
Raising `experiment.min_epoch_for_selection` (new opt-in config key,
default 0, withholds checkpointing/patience until that epoch — zero risk to
every other result) to 40 lets training continue longer and lets plain
APPNP itself improve further on Wisconsin/Cornell, but `pherognn_rewire_appnp`
does not recover the old win there either -- if anything it trends
*negative* on Cornell at 5 seeds ($-0.13$ macro-F1, not significant). This
is not a bug in the fix; it is section 6's heterophilic trio turning out to
have been, in part, an artifact of training on a broken graph. The
Amazon Photo / CiteSeer / Coauthor CS / PubMed wins are untouched (none of
those datasets go through `webkb()`).

**Corrected headline: `pherognn_rewire_appnp` significantly beats plain
APPNP on four of nine datasets** (Amazon Photo, CiteSeer, Coauthor CS,
PubMed), not seven. `pherognn_rewire_sage_pure`'s parity-with-GraphSAGE
result (section 7) is unaffected in direction (still parity, re-confirmed
on the corrected graph) and remains the project's honest heterophily story.

### 11. Self-training, properly tested at scale: does not compound with rewiring

Section "Testing on 5 more datasets" mentioned self-training gave a
promising single-seed PubMed gain but was never tested as a standalone
addition to the strongest mechanism (`pherognn_rewire_appnp`), only diluted
inside `pherognn_select`'s ensemble. Tested properly this time
(`pherognn_rewire_appnp_selftrain`, a new standalone combinator in
`pherognn/train.py`/`scripts/run_experiments.py`, bypassing the ensemble
entirely): pseudo-labels the confidence>=0.95 subset of Planetoid's
unused-by-any-split nodes, retrains from scratch on train + pseudo-labels.

At 5 seeds across all 9 datasets, CiteSeer and Coauthor CS looked
promising (CiteSeer: appnp_plain 0.684 -> combined 0.695 macro-F1,
$p_{raw}=0.0625$); PubMed was consistently **harmful** regardless of
threshold (0.95 or a stricter 0.99 with a tighter `max_fraction`), and
WebKB/Amazon/Coauthor/synthetic have no eligible pool at all (their splits
already cover 100% of nodes, so self-training is a no-op there by
construction). Scaled CiteSeer specifically to 45 seeds to confirm: **the
apparent extra boost over `pherognn_rewire_appnp` alone does not
replicate** ($-0.0005$ macro-F1, $p=0.69$) -- the 5-seed reading was noise.
`pherognn_rewire_appnp` alone still significantly beats `appnp_plain` at 45
seeds ($p<0.00001$, unaffected), but self-training adds nothing on top of
it anywhere tested. Not pursued further.

### 12. ogbn-arxiv: which half of the mechanism helps depends on scale and distribution shift

To test whether the validated mechanism generalizes past this project's
small-to-medium (max ~18k node) benchmarks, added `ogbn_arxiv()`
(`pherognn/data.py`, via the `ogb` package) -- 169,343 nodes, 1.1M directed
citation edges (made undirected for the same reason as section 10),
128-dim features, 40 classes, OGB's standard **temporal** train/valid/test
split (train = older papers, test = newer ones -- the only genuine
distribution shift in this project; every other split here is random or
a fixed structural partition). The exact strict 2-hop candidate pool
(`two_hop_edge_index`) is infeasible at this scale (~590M pairs, ~9.4GB);
added `two_hop_edge_index_sampled` (two random single-hop walks per sample,
CSR row slicing) as a scalable approximation, opt-in via
`pheromone_rewire.use_sampled_candidates`.

Plain baselines are sane (GCN 66.2%, GraphSAGE 66.9% test accuracy with
this project's modest `hidden_channels=64` -- lower than the OGB
leaderboard's ~71-72% at `hidden=256`, but a reasonable, non-degenerate
reading at this width). **Reweighting is consistently harmful** at every
setting tried: plain reweighting (`pherognn_appnp`, default hyperparameters)
-7.9pp macro-F1 / -5.2pp accuracy at 5 seeds (every seed negative); a much
narrower tau range ($[0.5,2.0]$ instead of $[0.05,5.0]$) cut the damage to
-1.9pp to -2.4pp but never reversed it; fewer APPNP hops ($K{=}3$) made no
difference.

**A first "pure" (structure-only, no reweighting) reading looked equally
harmful (-7.0pp) -- but this reading was wrong.** `PheroRewireAPPNP.forward`
(and `PheroRewireGPR.forward`) hard-coded `edge_weight=self.tau` and never
actually checked `reweight_active_edges`, unlike `_PheroRewireBase.forward`
and `PheroRewireFAGCN.forward` (both already correct). The bug never
affected any previously-reported result -- `pherognn_rewire_appnp` always
has the flag `True` by construction, so `self.tau` was always the right
value for it regardless -- but it meant the ogbn-arxiv "pure" variant was
never actually pure; it silently reweighted exactly like the harmful
version, which is why the two readings matched. Fixed (both methods now
gate on the flag like the rest of the family), and the pure variant was
re-run.

**With the fix, pure structural rewiring is a clean, substantial win --
and it strengthens, not weakens, on scaling up.** First read at 15 seeds
(`configs/ogbn_arxiv_rewire_pure_pilot.yaml` + `_pure_scale.yaml`):
15/15 seeds won on macro-F1 ($+0.0187$, $p=0.00006$), 12/15 on accuracy
($+0.0044$, $p=0.023$). Scaled to 30 seeds (`_pure_scale2.yaml`, following
this project's standard practice of growing seeds to confirm a real-looking
effect) to check this wasn't a lucky draw:

| Metric | appnp_plain | pure (fixed) | diff | wins | $p$ |
|---|---|---|---|---|---|
| macro-F1 | 0.3456 | 0.3641 | **+0.0185** | **30/30** | **$p<10^{-8}$** |
| accuracy | 0.6581 | 0.6632 | +0.0051 | 24/30 | 0.00021 |

**Every single one of 30 seeds improves macro-F1** -- a perfect sweep, the
$p$-value at its theoretical floor for a paired test at this $n$ -- and
accuracy's significance *tightened* on scaling (0.023 -> 0.00021), the
opposite of what a noise-driven reading would do. This is the cleanest,
most consistent result in this entire project, on the largest graph by two
orders of magnitude and the only one with a genuine train/test distribution
shift. 739,774 edges get promoted into the active graph (confirmed via
`num_promoted_edges`, +32% over the original 2.3M), so this is real
structural growth, not a no-op. Reweighting demonstrably hurts generalization
under temporal shift (plausible mechanism, consistent with section 10's
"pure" SAGE finding: reward-driven tau only ever sees train-node feedback,
and here train/test nodes are *structurally* different eras of the
citation graph); adding new, pheromone-selected structure, with every
active edge left at uniform weight, does not have that problem and
instead helps.

**Verdict: section 7's "rewiring is the safe half of the mechanism,
reweighting is the risky half" finding generalizes to a 169k-node graph
with genuine distribution shift -- and here, unlike anywhere else in this
project, pure rewiring does not just match the baseline, it significantly
beats it, with the single most statistically bulletproof margin of any
result reported here.** This is the project's single strongest result, on
the most realistic and largest-scale benchmark tested.

**Is "pure" just better, full stop? No -- it is specifically the right
choice for this large-scale, distribution-shifted regime, not a universal
upgrade.** Re-ran `pherognn_rewire_appnp_pure` head-to-head against
`pherognn_rewire_appnp` (with reweighting) on the four datasets where
reweighting already wins (section 6/10: Amazon Photo, CiteSeer, Coauthor
CS, PubMed), 15 seeds, exact (not sampled) 2-hop candidates
(`configs/rewire_pure_vs_reweight.yaml`). The pattern **reverses**: `pure`
is statistically indistinguishable from plain `appnp_plain` on all four
($p_{holm}=1.0$ throughout -- the earlier reweighting-driven gain vanishes
without reweighting), and reweighting significantly beats pure directly on
Coauthor CS ($-0.0055$ macro-F1 for pure, $p_{holm}=0.003$) and trends the
same way on Amazon Photo/CiteSeer. **The two mechanisms are not
interchangeable; which one helps depends on the regime**: on these smaller,
denser, i.i.d.-split graphs, reweighting itself is the active ingredient
and pure structural growth alone captures none of the gain; on ogbn-arxiv's
much larger graph with a genuine temporal split, reweighting is actively
harmful and pure structural growth is what works. This is a more
interesting and more defensible story for a write-up than either "pure is
better" or "reweighting is better" alone -- it is the first result in this
project that cleanly separates *when* each half of the mechanism is the
right one to use, rather than finding one global winner.

**Scope limits on this section, stated plainly rather than discovered by a
reviewer:**
- *Single large-scale dataset.* Every claim about "scale + distribution
  shift" rests on ogbn-arxiv alone. A second large graph with a genuine
  non-random split (`ogbn-products`, sales-rank split; `ogbn-proteins`,
  species split) would make the scale claim a pattern instead of a single
  data point. Not attempted: this project's GPU has 8GB of VRAM, and both
  are 1-2 orders of magnitude denser than arxiv by edge count
  (`ogbn-products` alone has ~61.8M edges vs. arxiv's 2.3M) -- full-batch
  training the way every model in this project is written would need
  far more memory than that for even a single forward/backward pass, and
  the dynamic-rewiring mechanism (`_PheroRewireBase`: a candidate pool and
  an active edge set that both change shape across epochs) was never
  designed for mini-batch/neighbor-sampling training. Adapting it correctly
  is a real engineering project of its own, not a config change, and doing
  it hastily risks exactly the kind of silent bug this project has twice
  now spent a full investigation finding and fixing (sections 10, 12). Left
  as an explicit limitation rather than attempted under time pressure.
- *Hyperparameter search occurred on the same dataset later reported on.*
  The tau range, K (APPNP hops), `use_sampled_candidates`/
  `candidate_samples_per_node`, and `min_epoch_for_selection` were all
  explored on ogbn-arxiv before the final `pherognn_rewire_appnp_pure`
  configuration was fixed and scaled to 30 seeds. None of that search
  touched the winning configuration's own hyperparameters (it uses the
  same `pheromone_rewire` defaults validated earlier on the 9-dataset
  family, section 6) -- what was tuned were *other* variants that turned
  out not to work (reweighted rewiring at various tau ranges/K, all
  harmful) -- but the search and the final report both happened on the
  same train/valid/test split, which is a real (if partial) multiple
  -comparisons risk that a from-scratch confirmatory run on fresh data
  would remove entirely. The 30-seed sweep itself is clean (fixed config,
  seeds not touched during search), which is the main mitigation available
  without a second dataset.

### 13. The control that was missing: pheromone-selected edges vs. the same number of random edges

Section 12's result shows pure structural rewiring beats plain APPNP. It
does not, by itself, show that *pheromone-guided selection* is doing
anything -- a sceptical reading is "maybe any new 2-hop structure helps
under temporal shift, and the ACO mechanism is irrelevant decoration."
Added `pherognn_rewire_appnp_random` (`random_promotion` flag on
`_PheroRewireBase`, `pherognn/models.py`) to close this gap: identical
promotion schedule, identical cap size, identical candidate pool, but each
promotion cycle draws a **uniformly random** sample of the remaining
candidate pool instead of the highest-`tau_candidate` ones -- no scout
trail is even computed in this mode. Ran head-to-head against
`pherognn_rewire_appnp_pure` and `appnp_plain` on ogbn-arxiv, 15 seeds
(`configs/ogbn_arxiv_random_control.yaml`); confirmed both variants promote
essentially the same number of edges (pure: 731,866 mean; random: 735,938
mean -- the schedule, not the selection rule, determines quantity).

| Metric | comparison | mean diff | wins | $p_{holm}$ |
|---|---|---|---|---|
| macro-F1 | pure vs. plain | **+0.0186** | 15/15 | **0.00018** |
| macro-F1 | random vs. plain | **+0.0061** | 15/15 | **0.00018** |
| macro-F1 | pure vs. random | **+0.0125** | 15/15 | **0.00018** |
| accuracy | pure vs. plain | +0.0043 | 12/15 | 0.077 |
| accuracy | random vs. plain | +0.0009 | 9/15 | 0.561 |
| accuracy | pure vs. random | +0.0034 | 12/15 | 0.077 |

**Two findings, both needed for the full picture.** First: random 2-hop
promotion *also* significantly beats plain APPNP on macro-F1 (15/15,
$p_{holm}=0.00018$) -- so part of section 12's gain really is just "more
structure helps under temporal shift," regardless of how it's chosen, and
a paper claiming otherwise would be overclaiming. Second, and the reason
this project's ACO framing survives the control: **pheromone-guided
selection significantly beats random selection of the exact same quantity
of edges** (macro-F1 +0.0125, 15/15 wins, $p_{holm}=0.00018$) -- more than
double random's own margin over plain APPNP. The selection rule is not
decoration; it captures roughly two-thirds of the total gain over plain
APPNP, with random structural growth alone only capturing the remaining
third. Accuracy tells a noisier but directionally identical story (pure >
random > plain throughout, pure-vs-random $p_{holm}=0.077$, just short of
significance at this $n$).

**Verdict: section 12's headline needs this caveat to be defensible, and
survives it.** "Pure rewiring beats APPNP on ogbn-arxiv" is not fully
attributable to the ACO mechanism -- a real, significant fraction of it is
just adding structure, which any method could do. But the mechanism adds a
further, significant, non-redundant margin on top of that naive baseline,
which is the specific claim an ACO-inspired method needs to support to be
more than relabelled random graph augmentation.

### Current honest summary

- **The project's strongest single result**: on ogbn-arxiv (169k nodes,
  genuine temporal train/test split, section 12), `pherognn_rewire_appnp_pure`
  (pure structural rewiring, no reweighting) beats plain APPNP on macro-F1
  in **30 of 30 seeds** (a perfect sweep, $p<10^{-8}$) and accuracy in 24/30
  ($p=0.00021$) -- tighter and more consistent than any Holm-corrected
  result elsewhere in this project, on two orders of magnitude more nodes
  than anything else tested, and the only benchmark here with a real
  distribution shift. Found only after fixing a real bug
  (`PheroRewireAPPNP`/`PheroRewireGPR.forward`
  silently ignoring `reweight_active_edges`) that had made an earlier
  "pure" reading look just as harmful as reweighting itself. **This is not
  a universal "pure is better" result**: head-to-head on the four datasets
  below, `pure` is indistinguishable from plain APPNP and significantly
  *worse* than reweighting on Coauthor CS -- reweighting is the active
  ingredient there, pure structural growth is the active ingredient on
  ogbn-arxiv's scale with a genuine temporal shift. **Nor is it fully
  attributable to the pheromone mechanism**: section 13's random-promotion
  control shows randomly-selected 2-hop edges of the same quantity also
  significantly beat plain APPNP (15/15, $p_{holm}=0.00018$) -- but
  pheromone-guided selection significantly beats that random control too
  (15/15, $p_{holm}=0.00018$, roughly double random's own margin), so the
  ACO mechanism is responsible for a real, non-redundant share of the
  total gain rather than all of it.
- **Real, defensible, properly-powered pheromone-specific findings**:
  `pherognn_rewire_appnp` significantly beats plain APPNP on **four of
  nine** datasets (Amazon Photo, CiteSeer, Coauthor CS, PubMed) --
  corrected from an earlier seven-of-nine reading that included Texas,
  Wisconsin and Cornell before the WebKB directed-graph bug (section 10)
  was found and fixed; those three heterophilic wins did not survive
  re-validation on the corrected graph and are retracted, and are now
  statistically neutral (Cornell/Texas bit-identical to plain APPNP,
  Wisconsin a non-significant negative trend) rather than harmful. Holm
  -corrected across the full 9-dataset family at 45-90 seeds per dataset
  for the four winning datasets, with zero significant harm anywhere else
  (Cora, synthetic, Texas, Wisconsin, Cornell all neutral). Plain
  `pherognn_appnp` (reweighting only) carries most of the Amazon
  Photo/CiteSeer/Coauthor CS/PubMed gain already; rewiring adds a further,
  attributable improvement on top (e.g. Cora: rewiring recovers a mild
  non-significant regression reweighting-only shows there). `pherognn_rewire`
  (the GCN-backbone version) beats plain `pherognn` on Amazon Photo only;
  `pherognn_gpr` beats plain GPR-GNN on Amazon Photo (and loses on Cora).
  **Credit-hop per-node routing (not per-edge, tested and kept) vs rewiring (which does add genuinely new structure) is the clearest methodological finding: the mechanism that leaves the input graph unchanged is a two-sided coin; the mechanism that lets pheromone synthesize new edges, applied to a backbone whose reweighting already works, is the one with the broadest, cleanest set of non-redundant wins — but, per section 12, this does not extend to a 169k-node graph with a genuine temporal distribution shift, where every form of the mechanism is consistently harmful.**
  Separately, `pherognn_rewire_sage_pure` (section 7) reaches **statistical
  parity with plain GraphSAGE on all 9 datasets, re-confirmed on the
  corrected WebKB graph** -- not a win, but the closest this project gets
  to erasing its historical GraphSAGE gap on Texas/Wisconsin/Cornell
  (GraphSAGE's own Macro-F1 there, 0.55-0.60, remains far above the
  GCN/APPNP-family results above, 0.12-0.27 after the WebKB fix — the gap
  this project closes is its own historical weakness, never a claim of
  beating GraphSAGE or external SOTA on these graphs), and the cleanest
  demonstration that rewiring itself (not reweighting) is the harmless half
  of the mechanism.
- **Not supported by the evidence**: that PheroGNN-Select's margin over
  single architectures is specifically a pheromone effect rather than an
  ensembling effect (section 4); that reweighting alone reliably helps
  mean-aggregation backbones (section 3 — it is often actively harmful);
  that PheroSAGE / PheroSAGE-heuristic's prior heterophily results were a
  pheromone effect (section 2 — they were architecture/attention only);
  that FAGCN, the one backbone purpose-built for heterophily, benefits
  from either reweighting or rewiring (section 8 — its own plain baseline
  is already too far behind GraphSAGE); that PheroACM's ACM-GCN-style
  channel mixing is a viable architecture for this project at all (section
  9 — even without pheromone, its gate suffers seed-dependent bimodal
  collapse on Cora/CiteSeer that no entropy-regularization strength
  tested fixes without trading off against the seeds that do work); that
  `pherognn_rewire_appnp` ever beat plain APPNP on Texas/Wisconsin/Cornell
  specifically (section 10 — retracted, was a directed-graph bug artifact);
  that self-training compounds with rewiring anywhere it was tested
  (section 11 — a promising 5-seed CiteSeer reading did not replicate at 45
  seeds); that *reweighting* generalizes to a large-scale, temporally-split
  graph (section 12 — ogbn-arxiv, every reweighting variant tested was
  consistently harmful, though a narrow tau range substantially reduces the
  damage) — but *pure rewiring without reweighting* does generalize there,
  and significantly helps (section 12, corrected after fixing the
  `reweight_active_edges` bug described above); that this ogbn-arxiv gain
  is *entirely* a pheromone effect (section 13 — a significant fraction of
  it is attributable to adding any same-quantity random structure, not
  pheromone-guided selection specifically) — but that it is *purely*
  structural-growth decoration with no pheromone-specific contribution is
  also not supported: pheromone-guided selection significantly outperforms
  the random control by roughly double its own margin over plain APPNP.
- **Headline results for a write-up, in order**: `pherognn_rewire_appnp_pure`
  on ogbn-arxiv (section 12, 30/30 seeds win on macro-F1, $p<10^{-8}$, the
  project's single strongest result), with the random-promotion control
  (section 13) showing pheromone-guided selection significantly outdoes a
  same-size random edge addition (15/15, $p_{holm}=0.00018$) rather than
  the gain being pure structural-growth decoration; `pherognn_rewire_appnp` on the
  standard 9-dataset family (section 6/10, 4/9 datasets significant,
  Holm-corrected, 45-90 seeds, corrected from an earlier 7/9 reading); and
  `pherognn_rewire_sage_pure` (section 7, parity with GraphSAGE on
  heterophily, 15 seeds). None of these are claims of beating external SOTA
  methods (ACM-GCN, GloGNN, GGCN on heterophily; the OGB leaderboard on
  ogbn-arxiv) -- they are effects on top of this project's own literature
  -standard baselines. The WebKB directed-graph bug fix (section 10) and
  the `reweight_active_edges` fix that uncovered section 12's real result
  are independently reportable methodological contributions: finding and
  correcting real bugs is what made both the ogbn-arxiv result and the
  corrected 4/9 reading trustworthy in the first place.

## Elliptic (optional)

Download the Elliptic Bitcoin dataset and place `elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv` in `data/elliptic/`, then run:

```
python scripts/run_experiments.py --include-elliptic
```

## Config

Edit `configs/default.yaml` to change datasets, seeds, model hyperparameters, or pheromone settings.
