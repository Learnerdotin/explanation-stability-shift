import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("results.csv")
SHIFTS = ["covariate", "noise", "label_prior", "concept"]
CONTROL = {"covariate": "resample", "label_prior": "resample",
           "noise": "none", "concept": "none"}
# datasets with only 4-5 features (rank correlations are coarse there)
SMALL = ["blood-transfusion-service-center", "banknote-authentication", "phoneme"]
COLORS = {"covariate": "#d62728", "noise": "#ff7f0e",
          "label_prior": "#1f77b4", "concept": "#2ca02c"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})

# --------------------------------------------------------------- helpers
def mean_ci(x):
    x = np.asarray(pd.Series(x).dropna(), float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))

def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty(len(p)); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj

def per_dataset_excess(data):
    """One row per (dataset, shift): accuracy drop and excess instability,
    averaged over models and seeds. Excess = control Spearman - shifted Spearman."""
    unit = data.groupby(["dataset", "model", "shift"], as_index=False)[
        ["acc_drop", "spearman"]].mean()
    wide = unit.pivot_table(index=["dataset", "model"], columns="shift",
                            values=["spearman", "acc_drop"])
    rows = []
    for (d, m), r in wide.iterrows():
        for s in SHIFTS:
            rows.append(dict(dataset=d, model=m, shift=s,
                             acc_drop=r[("acc_drop", s)],
                             excess=r[("spearman", CONTROL[s])] - r[("spearman", s)]))
    ex = pd.DataFrame(rows)
    return ex.groupby(["dataset", "shift"], as_index=False)[["acc_drop", "excess"]].mean()

def summarise(pm):
    out, ps = [], []
    for s in SHIFTS:
        g = pm[pm["shift"] == s]
        try:
            p = stats.wilcoxon(g["excess"].dropna()).pvalue
        except ValueError:
            p = 1.0
        ps.append(p)
        out.append(dict(shift=s, n_datasets=g["dataset"].nunique(),
                        acc_drop=g.acc_drop.mean(), acc_ci=mean_ci(g.acc_drop),
                        excess=g.excess.mean(), excess_ci=mean_ci(g.excess),
                        datasets_above_0=int((g.excess > 0).sum()), p=p))
    res = pd.DataFrame(out)
    res["p_holm"] = holm(ps)
    return res

# --------------------------------------------------------------- checks
print("=== DATA CHECK ===")
print("rows:", len(df), "| datasets:", df.dataset.nunique(), "| seeds:", df.seed.nunique())
print("conditions:", sorted(df["shift"].unique()))
if not {"none", "resample"}.issubset(set(df["shift"].unique())):
    raise SystemExit("Control rows missing: run benchmark.py with 'none' and 'resample'.")
present_small = [d for d in SMALL if d in set(df.dataset)]
print("small-feature datasets found:", present_small)

# --------------------------------------------------------------- 1. MAIN
pm_all = per_dataset_excess(df)
main = summarise(pm_all).set_index("shift").reindex(SHIFTS)
print("\n=== 1. MAIN RESULT (all datasets) ===")
print(main.round(3).to_string())
main.round(4).to_csv("final_table_main.csv")

# --------------------------------------------------------------- 2. ROBUSTNESS A
df_big = df[~df.dataset.isin(SMALL)]
pm_big = per_dataset_excess(df_big)
rob = summarise(pm_big).set_index("shift").reindex(SHIFTS)
print(f"\n=== 2. ROBUSTNESS A: without the {len(present_small)} small-feature datasets ===")
print(rob.round(3).to_string())
rob.round(4).to_csv("final_table_robustness.csv")
same_order = list(main.excess.sort_values().index) == list(rob.excess.sort_values().index)
print("Same ordering of shifts by excess instability in both analyses:", same_order)

# --------------------------------------------------------------- 3. ROBUSTNESS B
print("\n=== 3. ROBUSTNESS B: leave one dataset out ===")
lo = []
for d in sorted(df.dataset.unique()):
    s = summarise(per_dataset_excess(df[df.dataset != d])).set_index("shift")
    lo.append(dict(left_out=d, smallest=s.excess.idxmin(), largest=s.excess.idxmax(),
                   **{k: round(v, 3) for k, v in s.excess.items()}))
lo = pd.DataFrame(lo)
print(lo.to_string(index=False))
print(f"\nconcept is the smallest in {(lo.smallest == 'concept').sum()} of {len(lo)} leave-one-out runs")
print(f"noise is the largest in {(lo.largest == 'noise').sum()} of {len(lo)} leave-one-out runs")
lo.to_csv("final_table_leave_one_out.csv", index=False)

# --------------------------------------------------------------- 4. KEY FIGURE
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

ax = axes[0]
for s in SHIFTS:
    g = pm_all[pm_all["shift"] == s]
    ax.errorbar(main.loc[s, "acc_drop"], main.loc[s, "excess"],
                xerr=main.loc[s, "acc_ci"], yerr=main.loc[s, "excess_ci"],
                fmt="o", ms=9, capsize=3, color=COLORS[s], label=s)
ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("Accuracy drop")
ax.set_ylabel("Explanation change beyond control\n(control Spearman - shifted Spearman)")
ax.set_title("Accuracy drop vs explanation change (mean over datasets, 95% CI)")
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
rng = np.random.default_rng(0)
for i, s in enumerate(SHIFTS):
    g = pm_all[pm_all["shift"] == s]
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(g)), g.excess, s=22, alpha=0.7, color=COLORS[s])
    ax.hlines(main.loc[s, "excess"], i - 0.28, i + 0.28, color="k", lw=2)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(len(SHIFTS)), SHIFTS)
ax.set_ylabel("Explanation change beyond control")
ax.set_title("Each dot is one dataset (bar = mean)")
plt.tight_layout()
plt.savefig("fig_key_result.png", dpi=300)
plt.close()

print("\nSaved: fig_key_result.png, final_table_main.csv, final_table_robustness.csv,")
print("       final_table_leave_one_out.csv")

print("\n=== PER-DATASET EXCESS INSTABILITY ===")
print(pm_all.pivot(index="dataset", columns="shift", values="excess").round(3).to_string())
print("\n=== PER-DATASET NOISE FLOOR (no shift / resample) ===")
print(df[df["shift"].isin(["none", "resample"])].groupby(["dataset", "shift"]).spearman.mean().unstack().round(3).to_string())

w = pm_all.pivot(index="dataset", columns="shift", values="excess")
a = pm_all.pivot(index="dataset", columns="shift", values="acc_drop")
print("\n=== PAIRED TESTS: noise vs concept (same datasets) ===")
print("noise > concept in", int((w["noise"] > w["concept"]).sum()), "of", len(w), "datasets")
print("excess instability, noise vs concept: p =", round(stats.wilcoxon(w["noise"], w["concept"]).pvalue, 4))
print("accuracy drop, concept vs noise:     p =", round(stats.wilcoxon(a["concept"], a["noise"]).pvalue, 4))
print("median excess by shift:\n", w.median().round(3).to_string())