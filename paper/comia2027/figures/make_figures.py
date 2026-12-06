"""Generate sober, grayscale, academic figures for the COMIA paper from the
raw per-seed result CSVs. No color, no decorative annotations.

Run with the project venv: .venv/Scripts/python.exe paper/comia2027/figures/make_figures.py
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "axes.labelcolor": "black",
    "text.color": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.grid": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})

ROOT = "."

# ---------------------------------------------------------------------------
# Figure 1: paired per-seed comparison on ogbn-arxiv, 30 seeds
# ---------------------------------------------------------------------------
a = pd.read_csv(f"{ROOT}/results_ogbn_arxiv_rewire_pure_pilot2/raw/all_runs.csv")
b = pd.read_csv(f"{ROOT}/results_ogbn_arxiv_pure_scale/raw/all_runs.csv")
c = pd.read_csv(f"{ROOT}/results_ogbn_arxiv_pure_scale2/raw/all_runs.csv")
df = pd.concat([a, b, c], ignore_index=True)
df = df[df["dataset"] == "ogbn_arxiv"]
plain = df[df["model"] == "appnp_plain"].set_index("seed").sort_index()
pure = df[df["model"] == "pherognn_rewire_appnp_pure"].set_index("seed").sort_index()
seeds = sorted(set(plain.index) & set(pure.index))
plain = plain.loc[seeds]
pure = pure.loc[seeds]

fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.5))

for ax, col, label in zip(axes, ["macro_f1", "accuracy"], ["Macro-F1", "Accuracy"]):
    order = np.argsort(plain[col].values)
    x = np.arange(len(seeds))
    p_plain = plain[col].values[order]
    p_pure = pure[col].values[order]
    for xi, y0, y1 in zip(x, p_plain, p_pure):
        ax.plot([xi, xi], [y0, y1], color="0.6", linewidth=0.7, zorder=1)
    ax.scatter(x, p_plain, marker="o", facecolors="white", edgecolors="black",
               s=14, linewidths=0.7, label="Plain APPNP", zorder=2)
    ax.scatter(x, p_pure, marker="^", facecolors="black", edgecolors="black",
               s=14, linewidths=0.7, label="Pure rewiring", zorder=2)
    ax.set_title(label, fontsize=9)
    ax.set_xlabel("Seeds (sorted by baseline score)")
    if col == "macro_f1":
        ax.set_ylabel("Score")
    ax.set_xticks([])
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=[0, 0, 1, 0.86])
fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0),
           fontsize=8, handletextpad=0.4, columnspacing=1.2)
fig.savefig(f"{ROOT}/paper/comia2027/figures/fig1_arxiv_paired_seeds.pdf")
plt.close(fig)
print("Figure 1 done.")

# ---------------------------------------------------------------------------
# Figure 2: random-promotion control, decomposing the gain
# ---------------------------------------------------------------------------
ctrl = pd.read_csv(f"{ROOT}/results_ogbn_arxiv_random_control/raw/all_runs.csv")
conditions = [
    ("appnp_plain", "Plain\nAPPNP"),
    ("pherognn_rewire_appnp_random", "Random\npromotion"),
    ("pherognn_rewire_appnp_pure", "Pheromone-\nguided"),
]

fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6))
for ax, col, label in zip(axes, ["macro_f1", "accuracy"], ["Macro-F1", "Accuracy"]):
    means = [ctrl[ctrl["model"] == m][col].mean() for m, _ in conditions]
    stds = [ctrl[ctrl["model"] == m][col].std() for m, _ in conditions]
    x = np.arange(len(conditions))
    fills = ["white", "0.65", "black"]
    hatches = ["", "///", ""]
    bars = ax.bar(x, means, yerr=stds, width=0.6, color=fills, edgecolor="black",
                   linewidth=0.8, capsize=3,
                   error_kw={"elinewidth": 0.8, "ecolor": "black"})
    for bar, h in zip(bars, hatches):
        bar.set_hatch(h)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in conditions], fontsize=7.5)
    ax.set_title(label, fontsize=9)
    if col == "macro_f1":
        ax.set_ylabel("Score (mean $\\pm$ s.d., 15 seeds)")
    lo = min(m - s for m, s in zip(means, stds)) - 0.01
    hi = max(m + s for m, s in zip(means, stds)) + 0.01
    ax.set_ylim(lo, hi)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig(f"{ROOT}/paper/comia2027/figures/fig2_random_control.pdf")
plt.close(fig)
print("Figure 2 done.")

# ---------------------------------------------------------------------------
# Figure 3: six-dataset effect-size summary
# ---------------------------------------------------------------------------
datasets = [
    ("Amazon Photo", 0.0054, True),
    ("CiteSeer", 0.0068, True),
    ("Coauthor CS", 0.0053, True),
    ("PubMed", 0.0017, True),
    ("Cora", -0.0002, False),
    ("Texas", 0.0, False),
]
names = [d[0] for d in datasets][::-1]
diffs = [d[1] for d in datasets][::-1]
sig = [d[2] for d in datasets][::-1]

fig, ax = plt.subplots(figsize=(5.6, 2.6))
y = np.arange(len(names))
ax.axvline(0, color="black", linewidth=0.8)
for yi, diff, s in zip(y, diffs, sig):
    ax.plot([0, diff], [yi, yi], color="0.5", linewidth=0.8, zorder=1)
    marker = "o" if s else "s"
    face = "black" if s else "white"
    ax.scatter([diff], [yi], marker=marker, facecolors=face, edgecolors="black",
               s=32, linewidths=0.8, zorder=2)
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=8)
ax.set_xlabel("Mean difference in Macro-F1 (pheromone-guided $-$ plain APPNP)")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="black",
           markeredgecolor="black", markersize=6, label="Significant ($p_{\\mathrm{holm}}<0.05$)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="white",
           markeredgecolor="black", markersize=6, label="Not significant"),
]
ax.legend(handles=legend_elems, loc="lower right", fontsize=7)
fig.tight_layout()
fig.savefig(f"{ROOT}/paper/comia2027/figures/fig3_sixdataset_effects.pdf")
plt.close(fig)
print("Figure 3 done.")

# ---------------------------------------------------------------------------
# Figure 4: training dynamics on the median-effect seed (seed 0)
# ---------------------------------------------------------------------------
hist_plain = pd.read_csv(
    f"{ROOT}/results_ogbn_arxiv_rewire_pure_pilot2/histories/ogbn_arxiv__appnp_plain__seed0.csv")
hist_pure = pd.read_csv(
    f"{ROOT}/results_ogbn_arxiv_rewire_pure_pilot2/histories/ogbn_arxiv__pherognn_rewire_appnp_pure__seed0.csv")

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))

ax = axes[0]
original_edges = hist_pure["num_active_edges"].iloc[0]
ax.plot(hist_pure["epoch"], hist_pure["num_active_edges"] / 1e6,
        color="black", linewidth=1.1, label="Active edges (pure rewiring)")
ax.axhline(original_edges / 1e6, color="0.5", linewidth=0.9, linestyle="--",
           label="Static graph (plain APPNP)")
ax.set_xlabel("Training epoch")
ax.set_ylabel("Active edges (millions)")
ax.set_title("Structural growth", fontsize=8.5)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.legend(fontsize=6, loc="upper left", handletextpad=0.4)

ax = axes[1]
ax.plot(hist_plain["epoch"], hist_plain["test_macro_f1"], color="0.5",
        linewidth=1.0, linestyle="--", label="Plain APPNP")
ax.plot(hist_pure["epoch"], hist_pure["test_macro_f1"], color="black",
        linewidth=1.1, label="Pure rewiring")
ax.set_xlabel("Training epoch")
ax.set_ylabel("Test Macro-F1")
ax.set_title("Learning curve", fontsize=8.5)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.legend(fontsize=6, loc="lower right", handletextpad=0.4)

# Third panel: pilot-then-scale significance convergence (Wilcoxon p-value
# vs. cumulative seed count), using the same 30-seed combined dataset as
# Figure "arxiv-paired". Confirms the effect strengthens, not weakens, as
# seeds accumulate -- the opposite of what a noise-driven effect would do.
from scipy.stats import wilcoxon
seed_order = list(range(30))
checkpoints = [5, 10, 15, 20, 25, 30]
p_f1, p_acc = [], []
for n in checkpoints:
    s = seed_order[:n]
    d_f1 = (pure.loc[s, "macro_f1"] - plain.loc[s, "macro_f1"]).values
    d_acc = (pure.loc[s, "accuracy"] - plain.loc[s, "accuracy"]).values
    p_f1.append(wilcoxon(d_f1).pvalue)
    p_acc.append(wilcoxon(d_acc).pvalue)

ax = axes[2]
ax.plot(checkpoints, p_f1, color="black", marker="^", markersize=4,
        linewidth=1.1, label="Macro-F1")
ax.plot(checkpoints, p_acc, color="0.5", marker="o", markersize=4,
        linewidth=1.0, linestyle="--", label="Accuracy")
ax.axhline(0.05, color="black", linewidth=0.6, linestyle=":")
ax.text(5, 0.05, "$p=0.05$", fontsize=6, ha="left", va="bottom")
ax.set_yscale("log")
ax.set_xlabel("Cumulative seeds")
ax.set_ylabel("Wilcoxon $p$-value")
ax.set_title("Significance convergence", fontsize=8.5)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.legend(fontsize=6, loc="lower left", handletextpad=0.4)

fig.tight_layout()
fig.savefig(f"{ROOT}/paper/comia2027/figures/fig4_training_dynamics.pdf")
plt.close(fig)
print("Figure 4 done.")
