"""EDA 07: does each preprocessing idea actually help? Repeated stratified CV ablation with LightGBM."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score
from src.common import load, outdir, save, header, TARGET
from src.prep import prepare, CATS

tr, te = load()
D = outdir("eda/07_ablation")
PARAMS = dict(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=8)


def best_f1(y, p):
    ts = np.linspace(0.2, 0.8, 121)
    f = [f1_score(y, p > t) for t in ts]
    return max(f), ts[int(np.argmax(f))]


def cv(X, y, strat, seeds=(0, 1, 2)):
    out = []
    for s in seeds:
        oof = np.zeros(len(y))
        for trn, val in StratifiedKFold(5, shuffle=True, random_state=s).split(X, strat):
            m = lgb.LGBMClassifier(**PARAMS, random_state=s)
            m.fit(X.iloc[trn], y[trn], eval_set=[(X.iloc[val], y[val])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            oof[val] = m.predict_proba(X.iloc[val])[:, 1]
        out.append(oof)
    return np.mean(out, 0), out


def raw_frame(d):
    d = d.drop(columns=["id", TARGET], errors="ignore").copy()
    for c in d.select_dtypes(exclude="number"):
        d[c] = d[c].astype("category")
    return d


def feats(d):
    return d.drop(columns=["id", TARGET])


y = tr[TARGET].values
c0, _ = prepare(tr, te, fe=False)
strat = c0.cohort.astype(str) + "_" + tr[TARGET].astype(str)
hard = (c0.no_activity == 0).values

variants = {}
variants["A raw"] = raw_frame(tr)
variants["B raw + no_activity flag"] = raw_frame(tr).assign(no_activity=c0.no_activity.values)
variants["C clean (NaN restore)"] = feats(c0)
variants["D clean, no_activity->0"] = feats(prepare(tr, te, fe=False, no_activity_fill=0)[0])
cf, _ = prepare(tr, te, fe=True)
variants["E clean + FE"] = feats(cf)
variants["F clean + FE - cohort_pct"] = feats(cf).drop(columns=[c for c in cf if c.endswith("_cohort_pct")])
variants["G clean + FE - cohort cat"] = feats(cf).drop(columns=["cohort"])

header("Ablation (5-fold x 3 seeds, stratified by cohort x target)")
rows, oofs = [], {}
for name, X in variants.items():
    p, per_seed = cv(X, y, strat)
    oofs[name] = p
    f, t = best_f1(y, p)
    seed_f1 = [best_f1(y, q)[0] for q in per_seed]
    rows.append(dict(variant=name, n_feat=X.shape[1], auc=roc_auc_score(y, p), f1_at_05=f1_score(y, p > 0.5),
                     f1_best=f, thr=t, f1_seed_std=np.std(seed_f1),
                     auc_hard=roc_auc_score(y[hard], p[hard]), f1_hard=f1_score(y[hard], p[hard] > t)))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()})
res = pd.DataFrame(rows).set_index("variant")
print("\n" + res.round(4).to_string())
res.to_csv(D / "ablation.csv")

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
res.f1_best.plot.barh(ax=ax[0], xlim=(res.f1_best.min() - 0.01, res.f1_best.max() + 0.005)); ax[0].set_title("OOF F1 (best thr)")
res.auc_hard.plot.barh(ax=ax[1], xlim=(res.auc_hard.min() - 0.01, res.auc_hard.max() + 0.005)); ax[1].set_title("OOF AUC on hard subset (has activity)")
save(fig, D, "ablation.png")
