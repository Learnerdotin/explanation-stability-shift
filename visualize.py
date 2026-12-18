import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

df = pd.read_csv("results.csv")
MODELS = ["LogReg", "RandomForest", "HistGB", "MLP"]
SHIFTS = ["covariate", "noise", "label_prior", "concept"]
df = df[df["shift"].isin(SHIFTS)]   # drop the control rows (none, resample)
COLORS = {"LogReg": "#1f77b4", "RandomForest": "#2ca02c",
          "HistGB": "#ff7f0e", "MLP": "#9467bd"}

def ci95(x):
    x = pd.Series(x).dropna()
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0

# one row per (dataset, seed, model, shift): average over severities
unit = df.groupby(["dataset", "seed", "model", "shift"], as_index=False)[
    ["acc_drop", "spearman", "topk"]].mean()
unit["instability"] = 1 - unit["spearman"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})

# ---------------------------------------------------------------- Figure 1
# Heatmap: how stable are explanations? (rows = models, columns = shifts)
H = unit.pivot_table(index="model", columns="shift", values="spearman",
                     aggfunc="mean").reindex(index=MODELS, columns=SHIFTS)
fig, ax = plt.subplots(figsize=(6, 3.5))
im = ax.imshow(H.values, cmap="RdYlGn", vmin=0, vmax=1)
ax.set_xticks(range(len(SHIFTS)), SHIFTS)
ax.set_yticks(range(len(MODELS)), MODELS)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        ax.text(j, i, f"{H.values[i, j]:.2f}", ha="center", va="center")
fig.colorbar(im, label="Mean Spearman (1 = stable)")
ax.set_title("Explanation stability: model x shift")
plt.tight_layout(); plt.savefig("fig1_heatmap.png", dpi=300); plt.close()

# ---------------------------------------------------------------- Figure 2
# Grouped bars: accuracy drop and explanation stability side by side
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
w = 0.2
for k, (col, title, ylab) in enumerate([
        ("acc_drop", "Accuracy drop", "Baseline minus shifted accuracy"),
        ("spearman", "Explanation stability", "Spearman (1 = stable)")]):
    ax = axes[k]
    for i, m in enumerate(MODELS):
        g = unit[unit.model == m].groupby("shift")[col]
        mean = g.mean().reindex(SHIFTS)
        err = g.apply(ci95).reindex(SHIFTS)
        ax.bar(np.arange(len(SHIFTS)) + (i - 1.5) * w, mean, w, yerr=err,
               capsize=2, label=m, color=COLORS[m])
    ax.set_xticks(range(len(SHIFTS)), SHIFTS)
    ax.set_ylabel(ylab); ax.set_title(title)
    ax.axhline(0, color="k", lw=0.6)
axes[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig("fig2_accdrop_vs_stability.png", dpi=300); plt.close()

# ---------------------------------------------------------------- Figure 3
# Effect of shift severity
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for s in SHIFTS:
    g = df[df["shift"] == s].groupby("severity")
    axes[0].errorbar(g["acc_drop"].mean().index, g["acc_drop"].mean(),
                     yerr=g["acc_drop"].apply(ci95), marker="o", capsize=2, label=s)
    axes[1].errorbar(g["spearman"].mean().index, g["spearman"].mean(),
                     yerr=g["spearman"].apply(ci95), marker="o", capsize=2, label=s)
axes[0].set_title("Accuracy drop vs severity"); axes[0].set_ylabel("Accuracy drop")
axes[1].set_title("Explanation stability vs severity"); axes[1].set_ylabel("Spearman")
for ax in axes:
    ax.set_xlabel("Shift severity"); ax.set_xticks(sorted(df.severity.unique()))
axes[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig("fig3_severity.png", dpi=300); plt.close()

# ---------------------------------------------------------------- Figure 4
# Does explanation instability track accuracy loss? (RQ2)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
for ax, s in zip(axes, SHIFTS):
    g = unit[unit["shift"] == s].dropna(subset=["spearman"])
    for m in MODELS:
        gm = g[g.model == m]
        ax.scatter(gm.acc_drop, gm.instability, s=14, alpha=0.6,
                   color=COLORS[m], label=m)
    if len(g) > 3:
        rho = spearmanr(g.acc_drop, g.instability)[0]
        z = np.polyfit(g.acc_drop, g.instability, 1)
        xs = np.linspace(g.acc_drop.min(), g.acc_drop.max(), 20)
        ax.plot(xs, np.polyval(z, xs), "k--", lw=1)
        ax.set_title(f"{s}\nrho = {rho:.2f}")
    ax.set_xlabel("Accuracy drop")
axes[0].set_ylabel("Explanation instability (1 - Spearman)")
axes[0].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig("fig4_instability_vs_drop.png", dpi=300); plt.close()

# ---------------------------------------------------------------- Figure 5
# Spread across seeds and datasets
fig, ax = plt.subplots(figsize=(7, 3.8))
data = [unit[unit.model == m]["spearman"].dropna() for m in MODELS]
bp = ax.boxplot(data, patch_artist=True, showfliers=True)
ax.set_xticklabels(MODELS)
for patch, m in zip(bp["boxes"], MODELS):
    patch.set_facecolor(COLORS[m]); patch.set_alpha(0.6)
ax.set_ylabel("Spearman (1 = stable)")
ax.set_title("Spread of explanation stability across datasets and seeds")
plt.tight_layout(); plt.savefig("fig5_boxplot.png", dpi=300); plt.close()

print("Saved: fig1_heatmap.png, fig2_accdrop_vs_stability.png, fig3_severity.png,")
print("       fig4_instability_vs_drop.png, fig5_boxplot.png")