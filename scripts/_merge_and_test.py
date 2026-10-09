"""Merges the top-tier run (minus the models invalidated by the inert-pheromone
bug) with the re-fixed/new runs, then prints paired Wilcoxon signed-rank tests
(Holm-corrected within each comparison family) per dataset. Scratch analysis
script, not part of the package."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]


def load(path, models=None):
    df = pd.read_csv(ROOT / path)
    if models is not None:
        df = df[df.model.isin(models)]
    return df


def paired(df, dataset, model_a, model_b, metric="macro_f1"):
    a = df[(df.dataset == dataset) & (df.model == model_a)].sort_values("seed")[metric].values
    b = df[(df.dataset == dataset) & (df.model == model_b)].sort_values("seed")[metric].values
    n = min(len(a), len(b))
    if n < 3:
        return None
    a, b = a[:n], b[:n]
    diff = b - a
    if np.allclose(diff, 0):
        return dict(n=n, mean_a=a.mean(), mean_b=b.mean(), diff=0.0, p=1.0)
    try:
        _, p = wilcoxon(a, b)
    except ValueError:
        p = np.nan
    return dict(n=n, mean_a=a.mean(), mean_b=b.mean(), diff=(b - a).mean(), p=p)


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(idx):
        corrected = pvals[i] * (m - rank)
        running_max = max(running_max, corrected)
        adj[i] = min(running_max, 1.0)
    return adj


def report(df, model_a, model_b, label, metric="macro_f1"):
    datasets = sorted(df.dataset.unique())
    rows = []
    for ds in datasets:
        r = paired(df, ds, model_a, model_b, metric)
        if r is None:
            continue
        rows.append(dict(dataset=ds, **r))
    if not rows:
        print(f"[{label}] no data for {model_a} vs {model_b}")
        return
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].fillna(1.0).values)
    out["sig"] = out["p_holm"] < 0.05
    print(f"\n=== {label}: {model_a} vs {model_b} ({metric}) ===")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    toptier = load("results_toptier/raw/all_runs.csv")
    select_fix = load("results_select_refix/raw/all_runs.csv") if (ROOT / "results_select_refix/raw/all_runs.csv").exists() else None
    ablation = load("results_pheromone_ablation/raw/all_runs.csv") if (ROOT / "results_pheromone_ablation/raw/all_runs.csv").exists() else None
    rewire = load("results_rewire_pilot/raw/all_runs.csv") if (ROOT / "results_rewire_pilot/raw/all_runs.csv").exists() else None

    # baseline_select is unaffected by the fix; pherognn_select must come from
    # the re-fixed run if present, else fall back to the (stale) old one.
    merged = toptier[toptier.model != "pherognn_select"]
    if select_fix is not None:
        merged = pd.concat([merged, select_fix[select_fix.model == "pherognn_select"]], ignore_index=True)
        print("Using RE-FIXED pherognn_select from results_select_refix.")
    else:
        print("WARNING: results_select_refix not found yet -- pherognn_select numbers are STALE (pre-fix).")

    report(merged, "baseline_select", "pherognn_select", "fairness control (ensembling vs pheromone)")
    report(merged, "gcn", "pherognn", "pherognn vs gcn")
    report(merged, "fagcn_plain", "pherognn_fagcn", "pherognn_fagcn vs fagcn_plain (STALE pre-fix if ablation not merged below)")

    if ablation is not None:
        for plain, phero in [
            ("sage_plain", "pherognn_sage"), ("appnp_plain", "pherognn_appnp"),
            ("gcnii_plain", "pherognn_gcnii"), ("gpr_plain", "pherognn_gpr"),
            ("h2_plain", "pherognn_h2"), ("fagcn_plain", "pherognn_fagcn"),
        ]:
            report(ablation, plain, phero, "fixed backbone ablation")

    if rewire is not None:
        report(rewire, "gcn", "pherognn_rewire", "rewiring pilot")
        report(rewire, "pherognn", "pherognn_rewire", "rewiring pilot (vs reweight-only)")
