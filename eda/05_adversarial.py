"""EDA 05: adversarial validation train vs test (raw vs after label fixes) + KS drift per feature."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from scipy.stats import ks_2samp
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from src.common import load, outdir, save, header, TARGET, SEED

tr, te = load()
D = outdir("eda/05_adversarial")


def adv_auc(a, b, tag):
    X = pd.concat([a, b], ignore_index=True).drop(columns=["id", TARGET], errors="ignore")
    for c in X.select_dtypes(exclude="number"):
        X[c] = X[c].astype("category")
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=SEED)
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    clf.fit(X, y)
    imp = pd.Series(clf.booster_.feature_importance("gain"), X.columns).sort_values(ascending=False)
    print(f"[{tag}] adversarial AUC = {roc_auc_score(y, p):.4f}; top gain features: {imp.head(5).round(0).to_dict()}")
    return imp


header("Adversarial validation")
imp_raw = adv_auc(tr, te, "raw")
fix = lambda d: d.assign(code_module=d.code_module.replace("GGG", "M07"),
                         highest_education=d.highest_education.replace("A level", "A Level"))
imp_fix = adv_auc(fix(tr), fix(te), "after GGG->M07 & 'A level' fix")

header("Per-feature KS statistic train vs test (numeric) after fixes")
num = [c for c in tr.columns if tr[c].dtype.kind in "if" and c not in ("id", TARGET)]
ks = pd.Series({c: ks_2samp(tr[c], te[c]).statistic for c in num}).sort_values(ascending=False)
pv = pd.Series({c: ks_2samp(tr[c], te[c]).pvalue for c in num})
print(pd.DataFrame({"ks": ks, "p": pv[ks.index]}).head(10).round(4).to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
imp_raw.head(10)[::-1].plot.barh(ax=ax[0]); ax[0].set_title("Adversarial gain - RAW (module label leaks GGG)")
ks.head(15)[::-1].plot.barh(ax=ax[1]); ax[1].set_title("KS statistic train vs test (top 15)")
save(fig, D, "adversarial.png")
