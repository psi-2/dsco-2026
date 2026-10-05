"""EDA 08: the GGG / 'A level' corruption only exists in test, so CV on train cannot see it.
Simulate it: corrupt each validation fold exactly like test and compare raw vs cleaned pipelines."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
from src.common import load, outdir, save, header, TARGET
from src.prep import prepare

tr, te = load()
D = outdir("eda/08_shift_simulation")
P = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.6, verbose=-1, n_jobs=8)
ggg_rate = (te.code_module == "GGG").sum() / te.code_module.isin(["GGG", "M07"]).sum()
print(f"observed test corruption: {ggg_rate:.1%} of M07 rows renamed GGG, 100% of 'A Level' -> 'A level'")


def corrupt(d, rng):
    d = d.copy()
    m7 = d.index[d.code_module == "M07"]
    d.loc[rng.choice(m7, int(len(m7) * ggg_rate), replace=False), "code_module"] = "GGG"
    d["highest_education"] = d.highest_education.replace("A Level", "A level")
    return d


def raw_X(d, cats):
    X = d.drop(columns=["id", TARGET]).copy()
    for c in X.select_dtypes(exclude="number"):
        X[c] = pd.Categorical(X[c], categories=cats[c])
    return X


y = tr[TARGET].values
rng = np.random.default_rng(0)
res = {k: np.zeros(len(tr)) for k in ["raw_clean_val", "raw_corrupt_val", "pipeline_corrupt_val"]}
for trn, val in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y):
    a, b = tr.iloc[trn], tr.iloc[val]
    bc = corrupt(b, rng)
    cats = {c: sorted(set(a[c]) | set(bc[c]) | set(b[c])) for c in a.select_dtypes(exclude="number")}
    m = lgb.LGBMClassifier(**P, random_state=0).fit(raw_X(a, cats), a[TARGET])
    res["raw_clean_val"][val] = m.predict_proba(raw_X(b, cats))[:, 1]
    res["raw_corrupt_val"][val] = m.predict_proba(raw_X(bc, cats))[:, 1]
    xa, xb = prepare(a, bc.drop(columns=TARGET))
    m2 = lgb.LGBMClassifier(**P, random_state=0).fit(xa.drop(columns=["id", TARGET]), a[TARGET])
    res["pipeline_corrupt_val"][val] = m2.predict_proba(xb.drop(columns=["id", TARGET], errors="ignore"))[:, 1]

header("Effect of the test-only corruption")
out = pd.DataFrame({k: dict(auc=roc_auc_score(y, p), f1=f1_score(y, p > 0.5)) for k, p in res.items()}).T
print(out.round(4).to_string())
diff = np.abs(res["raw_clean_val"] - res["raw_corrupt_val"])
print(f"raw model: mean |dp| = {diff.mean():.4f}, rows with prediction flip @0.5: {((res['raw_clean_val'] > .5) != (res['raw_corrupt_val'] > .5)).mean():.2%}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
out.f1.plot.bar(ax=ax[0], ylim=(out.f1.min() - 0.02, out.f1.max() + 0.01), rot=0); ax[0].set_title("F1@0.5 under simulated test corruption")
ax[1].scatter(res["raw_clean_val"], res["raw_corrupt_val"], s=2, alpha=0.3); ax[1].plot([0, 1], [0, 1], "k--")
ax[1].set_xlabel("raw model, clean val"); ax[1].set_ylabel("raw model, corrupted val"); ax[1].set_title("Predictions move when labels are corrupted")
save(fig, D, "shift_simulation.png")
