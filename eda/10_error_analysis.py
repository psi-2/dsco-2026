"""EDA 10: where does the model fail? Per-segment F1 + LightGBM SHAP (pred_contrib) importance."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.metrics import f1_score, roc_auc_score
from src.common import load, outdir, save, header, TARGET, OUT
from src.prep import prepare
from src.modeling import Xy, LGB, best_f1

tr, te = load()
D = outdir("eda/10_error_analysis")
ctr, cte = prepare(tr, te)
X, y = Xy(ctr)
oof = np.load(OUT / "eda/09_model_compare/oof.npy", allow_pickle=True).item()
p = oof["blend_gbdt"]
f, t = best_f1(y, p)
yhat = (p > t).astype(int)
print(f"global OOF F1 {f:.4f} @ thr {t:.3f}")

header("Per-segment performance")
seg = pd.DataFrame({"y": y, "p": p, "yhat": yhat, "cohort": ctr.cohort.astype(str), "no_activity": ctr.no_activity,
                    "has_score": ctr.has_score, "no_sub": ctr.no_submission_by_cutoff,
                    "late_reg": ctr.late_registration, "prev": ctr.num_of_prev_attempts.clip(0, 2)})
def stats(g):
    return pd.Series(dict(n=len(g), risk=g.y.mean(), f1=f1_score(g.y, g.yhat, zero_division=0),
                          auc=roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else np.nan, pred_pos=g.yhat.mean()))
for k in ["no_activity", "has_score", "no_sub", "late_reg", "prev", "cohort"]:
    print(f"\n[{k}]\n" + seg.groupby(k).apply(stats).round(3).to_string())

header("Hardest segment: active students with a score -> what is uncertain?")
mid = seg[(seg.p > 0.35) & (seg.p < 0.65)]
print(f"rows with 0.35<p<0.65: {len(mid)} ({len(mid) / len(seg):.1%}), their risk rate {mid.y.mean():.3f}")

header("SHAP-style contributions (LightGBM pred_contrib, full train fit)")
m = lgb.LGBMClassifier(**{**LGB, "n_estimators": 900}, verbose=-1, random_state=0).fit(X, y)
contrib = m.predict(X, pred_contrib=True)[:, :-1]
shap = pd.Series(np.abs(contrib).mean(0), X.columns).sort_values(ascending=False)
print(shap.head(25).round(4).to_string())
print("\nfeatures with ~zero contribution:", shap[shap < 0.002].index.tolist())

fig, ax = plt.subplots(1, 3, figsize=(18, 6))
shap.head(25)[::-1].plot.barh(ax=ax[0]); ax[0].set_title("mean |contribution| (log-odds), top 25")
cs = seg.groupby("cohort").apply(stats)
ax[1].scatter(cs.risk, cs.f1, s=cs.n / 10)
for c, r in cs.iterrows():
    ax[1].annotate(c, (r.risk, r.f1), fontsize=7)
ax[1].set_xlabel("cohort risk rate"); ax[1].set_ylabel("cohort F1"); ax[1].set_title("F1 per cohort (size = n)")
for v, col in [(0, "C0"), (1, "C3")]:
    ax[2].hist(p[y == v], bins=60, alpha=.55, color=col, label=f"y={v}")
ax[2].axvline(t, c="k", ls="--"); ax[2].set_title("OOF probability by class"); ax[2].legend()
save(fig, D, "error_analysis.png")
