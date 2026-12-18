import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
model.fit(X_train, y_train)
print("accuracy:", model.score(X_test, y_test))

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

def get_models(seed):
    return{
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed),
        "HistGB": HistGradientBoostingClassifier(random_state=seed),
        "MLP": make_pipeline(StandardScaler(),
                             MLPClassifier((32,), max_iter=1000, random_state=seed)),
    }
    
for name, m in get_models(0).items():
    m.fit(X_train, y_train)
    print(name, round(m.score(X_test, y_test), 3))
    
def apply_shift(kind, severity, X, y, rng):
    X, y = X.copy(), y.copy()
    if kind == "none":
        return X, y
    if kind == "resample":
        idx = rng.choice(len(X), len(X))
        return X[idx], y[idx]
    sd = X.std(axis=0) + 1e-9
    
    if kind == "covariate":
        j = rng.integers(X.shape[1])
        z = (X[:, j] - X[:, j].mean()) / sd[j]
        w = np.exp(severity * z)
        w = w / w.sum()
        idx = rng.choice(len(X), len(X), p=w)
        return X[idx], y[idx]
    
    if kind == "noise":
        cols = rng.choice(X.shape[1], max(1, X.shape[1] // 3), replace=False)
        X[:, cols] += rng.normal(0, severity * sd[cols], size=(len(X), len(cols)))
        return X, y
    
    if kind == "label_prior":
        classes = np.unique(y)
        p_c = rng.dirichlet(np.ones(len(classes)) / severity)
        w = p_c[np.searchsorted(classes, y)]
        w = w / w.sum()
        idx = rng.choice(len(X), len(X), p=w)
        return X[idx], y[idx]
    
    if kind == "concept":
        j = rng.integers(X.shape[1])
        region = X[:, j] > np.median(X[:, j])
        flip = rng.random(len(y)) < min(0.5, 0.25 * severity)
        classes = np.unique(y)
        mask = region & flip
        y[mask] = rng.choice(classes, mask.sum())
        return X, y
    
    raise ValueError(kind)

rng = np.random.default_rng(0)
for kind in ["covariate", "noise", "label_prior", "concept"]:
    for sev in [0.5, 1.0, 2.0]:
        Xs, ys = apply_shift(kind, sev, X_test, y_test, rng)
        print(kind, sev, "->", round(model.score(Xs, ys), 3))
        
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr, kendalltau

def get_importance(model, X, y, seed):
    r = permutation_importance(model, X, y, n_repeats=10, random_state=seed, scoring="accuracy")
    return np.clip(r.importances_mean, 0, None)

def stability(a, b):
    if a.std() == 0 or b.std() == 0:
        return dict(spearman=np.nan, kendall=np.nan, cosine=np.nan, topk=np.nan)
    k = max(1, len(a) // 3)
    top = lambda v: set(np.argsort(-v)[:k])
    return dict(
        spearman=spearmanr(a, b)[0],
        kendall=kendalltau(a, b)[0],
        cosine=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
        topk=len(top(a) & top(b)) / k,
    )
    
base_imp = get_importance(model, X_test, y_test, 0)
print("top 5 features before shift:", np.argsort(-base_imp)[:5])

rng = np.random.default_rng(0)
for kind in ["covariate", "noise", "label_prior", "concept"]:
    Xs, ys = apply_shift(kind, 2.0, X_test, y_test, rng)
    imp = get_importance(model, Xs, ys, 0)
    s = stability(base_imp, imp)
    print(kind, "spearman:", round(s["spearman"], 3), "top-third overlap:", round(s["topk"],3))

OPENML_NAMES = ["credit-g", "diabetes", "blood-transfusion-service-center", "banknote-authentication", "ilpd", "phoneme" ]
Max_ROWS = 1500

def prepare(Xdf, y_raw, seed=0):
    X= Xdf.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.factorize(X[c].astype(str))[0]
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    X = X.loc[:, X.std() > 0]
    y = pd.factorize(pd.Series(y_raw).astype(str))[0]
    X = X.to_numpy(float)
    
    if len(X) > Max_ROWS:
        idx = np.random.default_rng(seed).choice(len(X), Max_ROWS, replace=False)
        X, y = X[idx], y[idx]
    return X, y

def load_openml_datasets():
    out = {}
    for name in OPENML_NAMES:
        try:
            d = fetch_openml(name, version=1, as_frame=True, parser="auto")
            X, y = prepare(d.data, d.target)
            if len(np.unique(y)) >= 2 and np.bincount(y).min() >= 20:
                out[name] = (X, y)
                print("loaded", name, X.shape)
            else:
                print("skipped", name, "(a class has fewer than 20 rows)")
        except Exception as e:
            print("skipped", name, "->", type(e).__name__, e)
            import traceback
            traceback.print_exc()
    return out
    
datasets = {
    "breast_cancer": load_breast_cancer(return_X_y=True),
    "wine": load_wine(return_X_y=True),
}
datasets.update(load_openml_datasets())

shift_kinds = ["covariate", "noise", "label_prior", "concept", "none", "resample"]
severities = [0.5, 1.0, 2.0]
rows = []

for dname, (X, y) in datasets.items():
    for seed in range(10):
        rng = np.random.default_rng(seed)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
        
        for mname, mdl in get_models(seed).items():
            mdl.fit(X_train, y_train)
            base_acc = mdl.score(X_test, y_test)
            base_imp = get_importance(mdl, X_test, y_test, seed)
            
            for kind in shift_kinds:
                for sev in severities:
                    Xs, ys = apply_shift(kind, sev, X_test, y_test, rng)
                    acc = mdl.score(Xs, ys)
                    imp = get_importance(mdl, Xs, ys, seed + 1000)
                    row = dict(dataset=dname, seed=seed, model=mname, shift=kind, severity=sev, base_acc=base_acc, shifted_acc=acc, acc_drop=base_acc - acc)
                    row.update(stability(base_imp, imp))
                    rows.append(row)
    print("done", dname)
    
df = pd.DataFrame(rows)
df.to_csv("results.csv", index=False)
print(df.groupby(["model", "shift"])[["acc_drop", "spearman", "topk"]].mean().round(3))