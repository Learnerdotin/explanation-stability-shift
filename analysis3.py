import itertools
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("results.csv")
MODELS = ["LogReg", "RandomForest", "HistGB", "MLP"]
SHIFTS = ["covariate", "noise", "label_prior", "concept"]
# which no-shift control matches each shift:
#   covariate / label_prior resample the rows -> compare with "resample"
#   noise / concept keep the same rows       -> compare with "none"
CONTROL = {"covariate": "resample", "label_prior": "resample",
           "noise": "none", "concept": "none"}

print("=== 0. DATA CHECK ===")
print("rows:", len(df), "| datasets:", df.dataset.nunique(), "| seeds:", df.seed.nunique())
print("conditions present:", sorted(df["shift"].unique()))
need = {"none", "resample"}
if not need.issubset(set(df["shift"].unique())):
    raise SystemExit("Missing control conditions. Re-run benchmark.py with 'none' and 'resample'.")
nan_n = int(df["spearman"].isna().sum())
print(f"undefined explanation scores (nan): {nan_n} of {len(df)} ({100*nan_n/len(df):.1f}%)")

# dataset-level: average over severities and seeds
unit = df.groupby(["dataset", "model", "shift"], as_index=False)[
    ["acc_drop", "spearman", "topk"]].mean()
D = unit.dataset.nunique()
print(f"Statistics use {D} datasets as independent blocks.\n")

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

# ----------------------------------------------------- 1. controls (noise floor)
print("=== 1. NOISE FLOOR: Spearman with NO shift ===")
ctrl = unit[unit["shift"].isin(["none", "resample"])].pivot_table(
    index="model", columns="shift", values="spearman", aggfunc="mean").reindex(MODELS).round(3)
print(ctrl.to_string())
print("(none = same rows, different permutation seed; resample = rows resampled uniformly)\n")

# ----------------------------------------------------- 2. excess instability
wide = unit.pivot_table(index=["dataset", "model"], columns="shift",
                        values=["spearman", "acc_drop"])
rows = []
for (d, m), r in wide.iterrows():
    for s in SHIFTS:
        c = CONTROL[s]
        rows.append(dict(dataset=d, model=m, shift=s,
                         acc_drop=r[("acc_drop", s)],
                         spearman=r[("spearman", s)],
                         control=r[("spearman", c)],
                         excess=r[("spearman", c)] - r[("spearman", s)]))
ex = pd.DataFrame(rows)

print("=== 2. EXCESS INSTABILITY = control Spearman - shifted Spearman ===")
print("(0 = no more change than the control; bigger = explanation moved more because of the shift)")
t2 = ex.groupby(["model", "shift"]).agg(
    acc_drop=("acc_drop", "mean"),
    excess=("excess", "mean"), excess_ci=("excess", mean_ci)).round(3)
print(t2.to_string())
t2.to_csv("table_excess_by_model.csv")

print("\nAveraged over models (one value per dataset, then mean +/- 95% CI over datasets):")
pm = ex.groupby(["dataset", "shift"], as_index=False)[["acc_drop", "excess"]].mean()
t2b = pm.groupby("shift").agg(
    acc_drop=("acc_drop", "mean"), excess=("excess", "mean"),
    excess_ci=("excess", mean_ci)).reindex(SHIFTS).round(3)
print(t2b.to_string())
t2b.to_csv("table_excess_overall.csv")

# is the excess different from 0 in each shift? (Wilcoxon over datasets)
print("\nIs the excess instability above 0? (Wilcoxon over datasets, Holm over 4 shifts)")
ps, labels = [], []
for s in SHIFTS:
    v = pm[pm["shift"] == s]["excess"].dropna()
    try:
        p = stats.wilcoxon(v).pvalue
    except ValueError:
        p = 1.0
    ps.append(p); labels.append((s, v.mean(), len(v)))
for (s, mu, n), p, q in zip(labels, ps, holm(ps)):
    print(f"  {s:12s} mean excess={mu:6.3f}  p={p:.4f}  Holm p={q:.4f}  n={n}")
print(f"  (with n={D} datasets the smallest possible p is {2/2**D:.4f})")

# ----------------------------------------------------- 3. models compared on excess
print("\n=== 3. DO MODELS DIFFER IN EXCESS INSTABILITY? (Friedman over datasets) ===")
fr = []
for s in SHIFTS:
    w = ex[ex["shift"] == s].pivot_table(index="dataset", columns="model", values="excess").dropna()
    w = w[[m for m in MODELS if m in w.columns]]
    if len(w) < 4:
        fr.append((s, np.nan, np.nan, len(w), {})); continue
    chi, p = stats.friedmanchisquare(*[w[c] for c in w.columns])
    ranks = w.rank(axis=1).mean().round(2).to_dict()   # rank 1 = smallest excess = most robust
    fr.append((s, chi, p, len(w), ranks))
adj = holm([f[2] if not np.isnan(f[2]) else 1.0 for f in fr])
for (s, chi, p, n, ranks), a in zip(fr, adj):
    print(f"{s:12s} chi2={chi:6.2f} p={p:.4f} Holm p={a:.4f} n={n}  mean rank (1=most robust): {ranks}")

# ----------------------------------------------------- 4. RQ2 on excess instability
print("\n=== 4. DOES EXCESS INSTABILITY TRACK ACCURACY LOSS? ===")
print("Spearman rho over (dataset, model) units; 95% CI by resampling DATASETS")
rng = np.random.default_rng(0)
dsets = ex.dataset.unique()
out = []
for s in SHIFTS + ["ALL"]:
    g = (ex if s == "ALL" else ex[ex["shift"] == s]).dropna(subset=["excess", "acc_drop"])
    if len(g) < 8:
        continue
    rho = stats.spearmanr(g.acc_drop, g.excess)[0]
    boots = []
    for _ in range(2000):
        pick = rng.choice(dsets, len(dsets), replace=True)
        b = pd.concat([g[g.dataset == d] for d in pick])
        if b.acc_drop.nunique() > 1 and b.excess.nunique() > 1:
            boots.append(stats.spearmanr(b.acc_drop, b.excess)[0])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    verdict = "interval excludes 0" if (lo > 0 or hi < 0) else "interval includes 0"
    print(f"{s:12s} rho={rho:6.3f}  95% CI [{lo:6.3f}, {hi:6.3f}]  n={len(g)}  ({verdict})")
    out.append(dict(shift=s, rho=rho, ci_low=lo, ci_high=hi, n=len(g)))
pd.DataFrame(out).to_csv("table_rq2_excess.csv", index=False)

print("\nSaved: table_excess_by_model.csv, table_excess_overall.csv, table_rq2_excess.csv")