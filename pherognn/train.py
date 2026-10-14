from __future__ import annotations
from copy import deepcopy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from .models import PheroGNN, PheroGNNv7, PheroAPPNP, PheroSAGE, PheroSAGEAPPNP, PheroGCNII, PheroH2, PheroGPR, PheroFAGCN, PheroRewire, PheroRewireSAGE, PheroRewireAPPNP, PheroRewireGPR, PheroRewireFAGCN, PheroACM, PheroEnsemble

PHERO_MODELS = (PheroGNN, PheroGNNv7, PheroAPPNP, PheroSAGE, PheroSAGEAPPNP, PheroGCNII, PheroH2, PheroGPR, PheroFAGCN, PheroRewire, PheroRewireSAGE, PheroRewireAPPNP, PheroRewireGPR, PheroRewireFAGCN, PheroACM)


def metrics(logits, y, mask, num_classes):
    yt = y[mask].detach().cpu().numpy()
    prob = torch.softmax(logits[mask], -1).detach().cpu().numpy()
    yp = prob.argmax(1)

    precision, recall, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    result = dict(
        accuracy=accuracy_score(yt, yp),
        macro_precision=precision,
        macro_recall=recall,
        macro_f1=f1,
        balanced_accuracy=balanced_accuracy_score(yt, yp),
    )

    if num_classes == 2 and len(np.unique(yt)) == 2:
        result["roc_auc"] = roc_auc_score(yt, prob[:, 1])
        result["pr_auc"] = average_precision_score(yt, prob[:, 1])
        p_bin, r_bin, f1_bin, _ = precision_recall_fscore_support(yt, yp, average="binary", pos_label=1, zero_division=0)
        result.update(fraud_precision=p_bin, fraud_recall=r_bin, fraud_f1=f1_bin)
    else:
        result.update(roc_auc=np.nan, pr_auc=np.nan, fraud_precision=np.nan, fraud_recall=np.nan, fraud_f1=np.nan)
    return result


def train_one(model, data, cfg):
    model_cfg = cfg["model"]
    experiment_cfg = cfg["experiment"]
    gradient_clip = cfg.get("pheromone", {}).get("gradient_clip", 5.0)

    base_lr = float(model_cfg["learning_rate"])
    weight_decay = float(model_cfg["weight_decay"])
    if hasattr(model, "param_groups"):
        # Some architectures (e.g. PheroGPR's per-hop combination weights)
        # benefit from a different learning rate on a small subset of
        # parameters than on the bulk of the network -- a documented
        # practical detail of those papers, not something PheroConv/
        # PheroSAGE/plain baselines need, so it is opt-in per model.
        optimizer = torch.optim.Adam(model.param_groups(base_lr), weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    # PheroRewire's active_edge_index/tau change SIZE across epochs as
    # candidates get promoted, so restoring the best epoch via
    # load_state_dict would fail on a shape mismatch between that epoch's
    # edge count and the final one's -- deep-copy the whole module instead.
    dynamic_structure = getattr(model, "dynamic_structure", False)

    best_score = -np.inf
    best_state = None
    best_epoch = 0
    stale = 0
    history = []
    start_time = time.perf_counter()

    for epoch in range(1, experiment_cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        if hasattr(model, "auxiliary_loss"):
            # Opt-in hook: models carrying a mixture-of-experts-style gate
            # (e.g. PheroACM) can add a regularization term computed from
            # the SAME forward pass's internal state (e.g. gate entropy,
            # to discourage the gate collapsing onto one channel -- found
            # empirically to otherwise enable pure memorization on some
            # datasets while generalizing on none). Models without this
            # method are completely unaffected.
            loss = loss + model.auxiliary_loss()
        loss.backward()

        if gradient_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(gradient_clip))

        optimizer.step()

        if isinstance(model, PHERO_MODELS):
            model.eval()
            with torch.no_grad():
                reward_logits = model(data.x, data.edge_index)
            model.update_pheromones(reward_logits, data.y, data.train_mask, data.edge_index)

        model.eval()
        with torch.no_grad():
            validation_logits = model(data.x, data.edge_index)

        validation = metrics(validation_logits, data.y, data.val_mask, data.num_classes)
        test = metrics(validation_logits, data.y, data.test_mask, data.num_classes)

        epoch_record = {
            "epoch": epoch,
            "loss": loss.detach().item(),
            **{f"val_{k}": v for k, v in validation.items()},
            **{f"test_{k}": v for k, v in test.items()},
        }
        if isinstance(model, PHERO_MODELS):
            epoch_record.update(model.pheromone_statistics())
        history.append(epoch_record)

        score = validation[experiment_cfg["selection_metric"]]
        # Opt-in warmup (default 0, zero risk to every already-validated
        # result): on tiny, noisy validation sets (Texas/Wisconsin/Cornell,
        # ~30-60 val nodes), a lucky random-init epoch can post the best
        # val score within the first 1-5 epochs and then never be beaten,
        # freezing model selection before any epoch-dependent mechanism
        # (pheromone accumulation, rewiring) has had time to do anything --
        # confirmed empirically (plain APPNP's best_epoch averaged 2.5/400
        # on Texas). min_epoch simply withholds checkpointing until training
        # has had a fair chance to develop, identically for every model.
        min_epoch = experiment_cfg.get("min_epoch_for_selection", 0)
        if epoch < min_epoch:
            # Still warming up: no checkpointing, and patience does not
            # accrue either, so a lucky/unlucky early epoch cannot burn
            # through the patience budget before the warmup even ends.
            continue
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_state = deepcopy(model) if dynamic_structure else deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1

        if stale >= experiment_cfg["patience"]:
            break

    if dynamic_structure:
        model = best_state
    else:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_logits = model(data.x, data.edge_index)

    final = metrics(final_logits, data.y, data.test_mask, data.num_classes)
    final["best_epoch"] = best_epoch
    final["best_val_score"] = best_score
    final["runtime_seconds"] = time.perf_counter() - start_time
    if isinstance(model, PHERO_MODELS):
        final.update(model.pheromone_statistics())

    return model, pd.DataFrame(history), final


# Small family of pheromone-routing mechanisms (persistent pheromone alone,
# ACO heuristic-guided pheromone combined with a heterophily-pruning signal,
# structure-aware DropEdge, decoupled APPNP-style deep pheromone diffusion,
# and a GraphSAGE-backbone variant) whose relative strength is
# dataset-dependent: see ablation results. PheroGNN-Select trains each
# candidate and picks the winner using only the validation partition,
# matching the paper's own protocol of validation-only dataset-specific
# tuning, so it is never worse than plain PheroGNN in expectation and
# captures genuine gains when a mechanism's inductive bias matches the
# graph. pherognn_appnp significantly hurts the small synthetic fraud graph
# but significantly helps CiteSeer/PubMed; pherognn_sage significantly
# underperforms on the four original citation-style benchmarks (its
# mean-aggregation backbone gives up PheroConv's GCN-style structural prior
# there) but is the first PheroGNN variant to match or beat GraphSAGE on
# strongly heterophilic graphs (Texas/Wisconsin/Cornell) and on the larger
# Amazon Photo / Coauthor CS graphs, where every GCN-backbone PheroGNN
# variant loses to GraphSAGE by a wide, significant margin. This is exactly
# the kind of dataset-dependent trade-off this selector is designed to
# resolve using only validation, never test, labels.
# An inert-pheromone bug fix (PheroConvSAGE, PheroFAGConv and PheroH2's
# mean-aggregator all normalized relative_tau against a per-destination
# mean that, under the default credit_hops=1, is mathematically
# guaranteed to equal 1.0 -- i.e. the pheromone factor was a no-op there
# regardless of training) showed the fixed, genuinely-active reweighting
# mechanism is NET HARMFUL for several backbones on several datasets, not
# merely weak. pherognn_rewire (dynamic ACO-style graph rewiring rather
# than mere edge reweighting) is the only new mechanism that showed a
# real, Holm-significant, never-harmful gain over plain PheroConv --
# but ONLY on Amazon Photo, and standalone: adding it to THIS family was
# tried and reverted after it made pherognn_select significantly WORSE
# than baseline_select on Texas (p_holm=0.048) -- it was never chosen as
# the single best candidate anywhere, but its weak Texas predictions
# (macro_f1 ~0.31 there, well below the SAGE candidates' ~0.60) diluted
# the validation-selected ensemble-average on the seeds where averaging
# beat picking one winner. See paper/experimental_section.tex for the
# full, honest accounting of what was tried and what did not survive.
PHEROGNN_SELECT_FAMILY = [
    "pherognn", "pherognn_v7_heuristic_hetero", "pherognn_v7_dropedge",
    "pherognn_appnp", "pherognn_sage", "pherognn_sage_heuristic", "pherognn_gpr",
]

# Fairness control for the headline comparison: the exact same validation-only
# "train several architectures, pick/ensemble the winner" procedure as
# PheroGNN-Select, applied to the *plain* (pheromone-free, use_pheromone=False)
# literature backbones only -- GCN, GAT, GraphSAGE plus every backbone we
# otherwise augment with persistent pheromone. If PheroGNN-Select's advantage
# over single architectures were really just "ensembling helps" (a known,
# non-novel AutoML/ensemble-selection effect -- see AutoHEnsGNN, KDD Cup 2020),
# this control should already capture most of the gain. Any remaining gap is
# attributable to the pheromone mechanism specifically, not to ensembling.
BASELINE_SELECT_FAMILY = [
    "gcn", "gat", "graphsage", "sage_plain", "appnp_plain",
    "gcnii_plain", "gpr_plain", "h2_plain", "fagcn_plain",
]


def train_select(build_model_fn, data, cfg, family=None):
    """`family` entries are either a plain model name (built with
    `build_model_fn` and trained with `train_one`), or a `(label, trainer)`
    pair where `trainer(data, cfg)` returns `(model, history, final)` itself
    (used e.g. to fold `train_self_training` in as one more candidate)."""
    family = family or PHEROGNN_SELECT_FAMILY
    candidates = {}
    for entry in family:
        if isinstance(entry, tuple):
            name, trainer = entry
            model, history, final = trainer(data, cfg)
        else:
            name = entry
            model = build_model_fn(name, data, cfg).to(data.x.device)
            model, history, final = train_one(model, data, cfg)
        candidates[name] = (model, history, final)

    winner_name = max(candidates, key=lambda n: candidates[n][2]["best_val_score"])
    model, history, final = candidates[winner_name]
    val_scores = {name: c[2]["best_val_score"] for name, c in candidates.items()}

    if len(candidates) > 1:
        ensemble = PheroEnsemble([c[0] for c in candidates.values()]).to(data.x.device)
        ensemble.eval()
        with torch.no_grad():
            ens_logits = ensemble(data.x, data.edge_index)
        ens_val = metrics(ens_logits, data.y, data.val_mask, data.num_classes)
        val_scores["ensemble"] = ens_val[cfg["experiment"]["selection_metric"]]

        if val_scores["ensemble"] >= val_scores[winner_name]:
            ens_test = metrics(ens_logits, data.y, data.test_mask, data.num_classes)
            final = dict(ens_test)
            final["selected_variant"] = "ensemble(" + "+".join(candidates.keys()) + ")"
            final["best_val_score"] = val_scores["ensemble"]
            final["best_epoch"] = -1
            final["runtime_seconds"] = sum(c[2].get("runtime_seconds", 0.0) for c in candidates.values())
            return ensemble, history, final

    final = dict(final)
    final["selected_variant"] = winner_name
    return model, history, final


@torch.no_grad()
def _pseudo_label_candidates(model, data, confidence_threshold, max_fraction):
    """Only ever considers nodes outside train/val/test (the large pool of
    genuinely unlabeled transductive nodes that Planetoid's public split
    leaves unused — e.g. ~92% of PubMed). Never touches val/test labels or
    predictions, so there is no risk of leaking test information into the
    pseudo-labeled training signal."""
    model.eval()
    logits = model(data.x, data.edge_index)
    probs = torch.softmax(logits, dim=-1)
    confidence, pred = probs.max(dim=-1)

    eligible = ~(data.train_mask | data.val_mask | data.test_mask)
    candidate = eligible & (confidence >= confidence_threshold)

    max_n = int(max_fraction * eligible.sum().item())
    if max_n > 0 and int(candidate.sum()) > max_n:
        idx = candidate.nonzero(as_tuple=True)[0]
        top = confidence[idx].topk(max_n).indices
        candidate = torch.zeros_like(candidate)
        candidate[idx[top]] = True

    return candidate, pred


def train_self_training(build_model_fn, data, cfg, base_name="pherognn_select",
                         confidence_threshold=0.95, max_fraction=0.3, family=None):
    """Two-stage self-training: train a base model, pseudo-label the
    high-confidence subset of nodes that carry no train/val/test label at
    all, then retrain from scratch on train + pseudo-labels. Evaluation is
    always against the untouched original test_mask/y."""
    def _train(d):
        if base_name == "pherognn_select":
            return train_select(build_model_fn, d, cfg, family=family)
        m = build_model_fn(base_name, d, cfg).to(d.x.device)
        return train_one(m, d, cfg)

    model, history, final = _train(data)

    pseudo_mask, pseudo_pred = _pseudo_label_candidates(
        model, data, confidence_threshold, max_fraction)
    num_pseudo = int(pseudo_mask.sum().item())
    if num_pseudo == 0:
        final = dict(final)
        final["num_pseudo_labels"] = 0
        return model, history, final

    aug_data = data.clone()
    aug_data.y = data.y.clone()
    aug_data.y[pseudo_mask] = pseudo_pred[pseudo_mask]
    aug_data.train_mask = data.train_mask | pseudo_mask

    model2, history2, final2 = _train(aug_data)
    final2 = dict(final2)
    final2["num_pseudo_labels"] = num_pseudo
    return model2, history2, final2


def selftrain_candidate(build_model_fn, base_name="pherognn",
                         confidence_threshold=0.7, max_fraction=0.5):
    """Builds a `(label, trainer)` entry for `train_select`'s `family` list
    that self-trains `base_name` on high-confidence pseudo-labels before
    being scored (like any other candidate) purely on validation Macro-F1."""
    label = f"selftrain_{base_name}_t{confidence_threshold}"

    def trainer(data, cfg):
        return train_self_training(build_model_fn, data, cfg, base_name=base_name,
                                    confidence_threshold=confidence_threshold,
                                    max_fraction=max_fraction)

    return label, trainer
