"""EDA 09: LightGBM vs XGBoost vs CatBoost vs logistic baseline on identical folds; blend; public/private gap simulation."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
from src.common import load, outdir, save, header, TARGET, OUT
from src.prep import prepare, CATS
from src.modeling import run_cv, folds, best_f1, Xy, LGB, XGB, CAT, SEEDS

tr, te = load()
D = outdir("eda/09_model_compare")
ctr, cte = prepare(tr, te)
X, y = Xy(ctr)
strat = ctr.cohort.astype(str) + "_" + ctr[TARGET].astype(str)
hard = (ctr.no_activity == 0).values

R = {}
for kind, params in [("lgb", LGB), ("xgb", XGB), ("cat", CAT)]:
    R[kind] = run_cv(kind, params, X, y, strat)
    print(f"{kind}: AUC {roc_auc_score(y, R[kind]['oof']):.4f}  best-iter median {np.median(R[kind]['iters']):.0f}")

num = [c for c in X if c not in CATS]
lr = make_pipeline(ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in CATS if c in X])]),
    LogisticRegression(C=0.3, max_iter=3000))
oofs = []
for s in SEEDS:
    o = np.zeros(len(y))
    for trn, val in folds(strat, s):
        o[val] = lr.fit(X.iloc[trn], y[trn]).predict_proba(X.iloc[val])[:, 1]
    oofs.append(o)
R["logreg"] = dict(oof=np.mean(oofs, 0), oof_seeds=oofs)

rk = lambda p: rankdata(p) / len(p)
R["blend_gbdt"] = dict(oof=(R["lgb"]["oof"] + R["xgb"]["oof"] + R["cat"]["oof"]) / 3)
R["blend_all"] = dict(oof=0.3 * R["lgb"]["oof"] + 0.3 * R["xgb"]["oof"] + 0.3 * R["cat"]["oof"] + 0.1 * R["logreg"]["oof"])

header("OOF comparison (5-fold x 3 seeds, identical folds)")
rows = []
for k, r in R.items():
    f, t = best_f1(y, r["oof"])
    rows.append(dict(model=k, auc=roc_auc_score(y, r["oof"]), f1_05=f1_score(y, r["oof"] > 0.5), f1_best=f, thr=t,
                     auc_hard=roc_auc_score(y[hard], r["oof"][hard]),
                     f1_seed_std=np.std([best_f1(y, q)[0] for q in r.get("oof_seeds", [r["oof"]])])))
res = pd.DataFrame(rows).set_index("model")
print(res.round(4).to_string())
print("\nOOF correlation:\n", pd.DataFrame({k: R[k]["oof"] for k in ["lgb", "xgb", "cat", "logreg"]}).corr().round(4))

header("Public(30%) / private(70%) gap simulation on OOF of best blend at its threshold")
best = res.f1_best.idxmax(); p = R[best]["oof"]; t = res.loc[best, "thr"]
rng = np.random.default_rng(0); gaps, pubs, privs = [], [], []
n = 6502
for _ in range(2000):
    idx = rng.choice(len(y), n, replace=False); cut = int(0.3 * n)
    a, b = idx[:cut], idx[cut:]
    pubs.append(f1_score(y[a], p[a] > t)); privs.append(f1_score(y[b], p[b] > t))
gaps = np.array(pubs) - np.array(privs)
print(f"model={best} thr={t:.3f}: public F1 {np.mean(pubs):.4f}±{np.std(pubs):.4f}, private F1 {np.mean(privs):.4f}±{np.std(privs):.4f}")
print(f"|public-private| gap: median {np.median(np.abs(gaps)):.4f}, 95th pct {np.quantile(np.abs(gaps), .95):.4f}")
print("-> any LB difference smaller than ~2x public std is noise; do not chase it")

np.save(OUT / "eda/09_model_compare/oof.npy", {k: v["oof"] for k, v in R.items()}, allow_pickle=True)
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
res.f1_best.plot.barh(ax=ax[0], xlim=(res.f1_best.min() - .01, res.f1_best.max() + .005)); ax[0].set_title("OOF F1 (best threshold)")
ts = np.linspace(0.2, 0.8, 121)
for k in ["lgb", "cat", best]:
    ax[1].plot(ts, [f1_score(y, R[k]["oof"] > u) for u in ts], label=k)
ax[1].set_title("F1 vs threshold"); ax[1].legend(); ax[1].set_xlabel("threshold")
ax[2].hist(pubs, bins=50, alpha=.6, label="public 30%"); ax[2].hist(privs, bins=50, alpha=.6, label="private 70%")
ax[2].set_title("Simulated LB F1 spread"); ax[2].legend()
save(fig, D, "model_compare.png")
