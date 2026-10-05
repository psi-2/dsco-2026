"""EDA 12: last enhancement attempts - feature pruning, more cohort-relative features, stacking vs mean blend."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from src.common import load, outdir, save, header, TARGET, OUT
from src.prep import prepare, ACT
from src.modeling import run_cv, best_f1, Xy, LGB

tr, te = load()
D = outdir("eda/12_enhance")
ctr, _ = prepare(tr, te)
X, y = Xy(ctr)
strat = ctr.cohort.astype(str) + "_" + ctr[TARGET].astype(str)
hard = (ctr.no_activity == 0).values

ZERO = ["score_std", "submission_delay_Assessment_1", "assessments_due_Assessment_2", "late_registration",
        "assessments_due_total", "missed_due", "week4_zero", "submitted_count", "has_score",
        "assessment_completion_rate", "assessment_completion_rate_Assessment_1",
        "assessment_completion_rate_Assessment_2", "no_activity"]
extra = X.copy()
for c in [a for a in ACT if a in X] + ["score_Assessment_2", "studied_credits", "avg_submission_delay", "inter_per_credit"]:
    extra[f"{c}_cpct2"] = ctr.groupby("cohort")[c].rank(pct=True)
    extra[f"{c}_cz"] = (ctr[c] - ctr.groupby("cohort")[c].transform("mean")) / ctr.groupby("cohort")[c].transform("std")
extra = extra.loc[:, ~extra.T.duplicated()]

V = {"base (clean+FE)": X, "prune ~0-SHAP features": X.drop(columns=ZERO),
     "+ cohort pct/z for all activity": extra}
header("Feature-set variants (LightGBM, 5-fold x 3 seeds)")
rows = []
for k, Xv in V.items():
    r = run_cv("lgb", LGB, Xv, y, strat)
    f, t = best_f1(y, r["oof"])
    rows.append(dict(variant=k, n_feat=Xv.shape[1], auc=roc_auc_score(y, r["oof"]), f1=f, thr=t,
                     auc_hard=roc_auc_score(y[hard], r["oof"][hard])))
    print(rows[-1])
res = pd.DataFrame(rows).set_index("variant")
print(res.round(4).to_string())

header("Stacking (logistic on OOF logits) vs mean blend, using eda/09 OOFs")
o = np.load(OUT / "eda/09_model_compare/oof.npy", allow_pickle=True).item()
base = ["lgb", "xgb", "cat", "logreg"]
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
Z = np.column_stack([logit(o[k]) for k in base])
stk = cross_val_predict(LogisticRegression(C=1.0), Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=7),
                        method="predict_proba")[:, 1]
for name, p in [("mean gbdt", o["blend_gbdt"]), ("mean all", o["blend_all"]), ("stack LR", stk)]:
    print(f"{name:10s} AUC {roc_auc_score(y, p):.4f}  F1 {best_f1(y, p)[0]:.4f}")
print("stack weights:", dict(zip(base, LogisticRegression(C=1.0).fit(Z, y).coef_[0].round(3))))

fig, ax = plt.subplots(figsize=(7, 3))
res.auc.plot.barh(ax=ax, xlim=(res.auc.min() - .002, res.auc.max() + .001)); ax.set_title("OOF AUC by feature set")
save(fig, D, "enhance.png")
