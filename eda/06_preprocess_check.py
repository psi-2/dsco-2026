"""EDA 06: apply src/prep.clean + add_features and verify the output is what the EDA promised."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from src.common import load, outdir, save, header, TARGET
from src.prep import prepare, ACT, SCORE, A1, A2, WEEKS, DROP

tr, te = load()
D = outdir("eda/06_preprocess_check")
ctr, cte = prepare(tr, te)

header("Assertions: every promise of the cleaning step")
checks = {
    "no inf in numeric features": not np.isinf(ctr.select_dtypes("number")).any().any(),
    "activity_day range is 0..28": ctr.last_activity_day.max() == 28,
    "train/test category sets identical": all(set(ctr[c].dropna()) == set(cte[c].dropna())
                                              for c in ["code_module", "highest_education", "region", "imd_band"]),
    "no GGG left": "GGG" not in set(cte.code_module),
    "row order/id preserved": (ctr.id.values == tr.id.values).all() and (cte.id.values == te.id.values).all(),
    "no placeholder 77 in avg_score": not (ctr.avg_score == 77).sum() > (tr[(tr.has_score == 1)].avg_score == 77).sum(),
    "activity NaN iff no_activity": (ctr[ACT[0]].isna() == ctr.no_activity.eq(1)).all(),
    "score NaN iff has_score=0": (ctr.avg_score.isna() == ctr.has_score.eq(0)).all(),
    "A1 score NaN iff A1 not completed": (ctr.score_Assessment_1.isna() == ctr.assessment_completion_rate_Assessment_1.eq(0)).all(),
    "volume == sum(weeks) on active rows": np.allclose(ctr.loc[ctr.no_activity == 0, "interaction_volume"],
                                                        ctr.loc[ctr.no_activity == 0, WEEKS].sum(1)),
    "span == last-first on active rows": (ctr.activity_span_days == ctr.last_activity_day - ctr.first_activity_day)[ctr.no_activity == 0].all(),
    "dropped cols gone": not set(DROP) & set(ctr.columns),
    "imd_num monotone risk": ctr.groupby("imd_num")[TARGET].mean().is_monotonic_decreasing or
                             ctr.groupby("imd_num")[TARGET].mean().corr(pd.Series(range(10), dtype=float)) < -0.9,
}
for k, v in checks.items():
    print(f"[{'OK' if v else 'FAIL'}] {k}")
print("\nGenuine 77 scores kept:", (ctr.avg_score == 77).sum(), "| no_activity train/test:",
      ctr.no_activity.mean().round(4), cte.no_activity.mean().round(4))
print("highest_education levels:", ctr.highest_education.value_counts().to_dict())
print("region levels:", sorted(ctr.region.cat.categories))

header("Univariate ROC-AUC (|AUC-0.5|) raw vs cleaned, NaN treated as its own value via rank")
def uauc(s, y):
    s = s.astype(float)
    if s.isna().any():
        s = s.fillna(s.min() - 1)
    a = roc_auc_score(y, s)
    return max(a, 1 - a)
rows = []
for c in ACT[:6] + SCORE[:3] + A2[:1] + A1[:1] + ["registration_days_from_start"]:
    if c in ctr and c in tr:
        rows.append((c, uauc(tr[c], tr[TARGET]), uauc(ctr[c], ctr[TARGET])))
new = [c for c in ctr.columns if c not in tr.columns and ctr[c].dtype.kind in "if"]
rows += [(c, np.nan, uauc(ctr[c], ctr[TARGET])) for c in new]
u = pd.DataFrame(rows, columns=["feature", "auc_raw", "auc_clean"]).set_index("feature")
print(u.sort_values("auc_clean", ascending=False).round(4).to_string())

header("Per-class view of cleaned features (what the model now sees)")
show = ["interaction_volume", "days_since_last_activity", "avg_score", "score_Assessment_2",
        "registration_days_from_start", "active_days", "week4_interactions", "interaction_volume_cohort_pct"]
print(ctr.groupby(TARGET)[show].agg(["median", lambda s: s.isna().mean()]).round(3).T.to_string())

fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for c, ax in zip(show, axes.ravel()):
    raw = tr[c] if c in tr else None
    for y, col in [(0, "C0"), (1, "C3")]:
        v = ctr.loc[ctr[TARGET] == y, c].dropna()
        if c in ("interaction_volume", "week4_interactions"):
            v = np.log1p(v)
        ax.hist(v, bins=50, alpha=0.5, density=True, color=col, label=f"y={y} (NaN {ctr.loc[ctr[TARGET]==y, c].isna().mean():.0%})")
    ax.set_title(c + (" [log1p]" if c in ("interaction_volume", "week4_interactions") else "")); ax.legend(fontsize=7)
save(fig, D, "cleaned_per_class.png")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for c, ax in zip(["interaction_volume", "avg_score", "score_Assessment_1"], axes):
    tf = (lambda s: np.log1p(s)) if c == "interaction_volume" else (lambda s: s)
    ax.hist(tf(tr[c]), bins=60, alpha=0.5, label="raw (with placeholders)", color="grey")
    ax.hist(tf(ctr[c].dropna()), bins=60, alpha=0.6, label="cleaned (placeholders->NaN)", color="C2")
    ax.set_title(c); ax.legend(fontsize=7); ax.set_yscale("log")
save(fig, D, "before_after.png")
