"""EDA 03: detect median-imputed placeholders and verify the documented feature formulas."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.common import load, outdir, save, header, TARGET

tr, te = load()
D = outdir("eda/03_imputation_consistency")
al = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)

SCORE_COLS = ["avg_score", "median_score", "max_score", "min_score", "score_std", "score_trend",
              "avg_submission_delay", "median_submission_delay", "max_submission_delay", "min_submission_delay",
              "weighted_score_total", "submitted_count", "late_submission_count"]
A1 = ["score_Assessment_1", "weighted_score_Assessment_1", "submission_delay_Assessment_1", "submitted_Assessment_1"]
A2 = ["score_Assessment_2", "weighted_score_Assessment_2", "submission_delay_Assessment_2", "submitted_Assessment_2"]

header("Value of each score column when the student has NO score (has_score=0)")
ns = al[al.has_score == 0]
fill = {c: ns[c].mode()[0] for c in SCORE_COLS + A1 + A2}
print(pd.DataFrame({"fill_value": fill,
                    "share_eq_fill|has_score=0": {c: (ns[c] == v).mean() for c, v in fill.items()},
                    "share_eq_fill|has_score=1": {c: (al.loc[al.has_score == 1, c] == v).mean() for c, v in fill.items()}}).round(4))

header("Per-assessment fill: A1 columns when A1 not completed, A2 columns when A2 not completed")
for name, cols, flag in [("A1", A1, "assessment_completion_rate_Assessment_1"), ("A2", A2, "assessment_completion_rate_Assessment_2")]:
    for f in (0, 1):
        s = al[al[flag] == f]
        print(f"{name} completed={f} n={len(s)}:", {c: s[c].value_counts(normalize=True).head(2).round(3).to_dict() for c in cols[:3]})

header("Are the 'imputed' values distinguishable from real ones with the same value? (score=77)")
real77 = al[(al.has_score == 1) & (al.assessment_completion_rate_Assessment_2 == 1) & (al.score_Assessment_2 == 77)]
fake77 = al[(al.has_score == 0)]
print(f"genuine A2 score==77: n={len(real77)} risk={real77[TARGET].mean():.3f} | placeholder rows risk={fake77[TARGET].mean():.3f}")

header("has_score / no_submission / completion cross-tab (train) with risk")
print(tr.groupby(["has_score", "no_submission_by_cutoff", "assessment_completion_rate"])[TARGET].agg(["mean", "size"]).round(3))
print("\nhas_score=0 & no_submission=0 means: nothing scored and nothing missed -> due assessment not graded yet?")
print(tr[(tr.has_score == 0) & (tr.no_submission_by_cutoff == 0)].groupby(["code_module", "code_presentation"]).size())

header("Formula checks (share of rows violating, |diff|>1e-6 or >1% relative)")
def bad(a, b, rel=0.01):
    a, b = a.astype(float), b.astype(float)
    return ~np.isclose(a, b, rtol=rel, atol=1e-6, equal_nan=True)
wk = al[["week1_interactions", "week2_interactions", "week3_interactions", "week4_interactions"]]
checks = {
    "early = w1+w2": bad(al.early_interactions, wk.iloc[:, :2].sum(1)),
    "late = w3+w4": bad(al.late_interactions, wk.iloc[:, 2:].sum(1)),
    "volume = early+late": bad(al.interaction_volume, al.early_interactions + al.late_interactions),
    "volume = sum(weeks)": bad(al.interaction_volume, wk.sum(1)),
    "per_active_day = vol/active_days": bad(al.avg_interactions_per_active_day, al.interaction_volume / al.active_days),
    "avg_daily == per_active_day": bad(al.avg_daily_interactions, al.avg_interactions_per_active_day),
    "per_active_week = vol/active_weeks": bad(al.avg_interactions_per_active_week, al.interaction_volume / al.active_weeks),
    "active_weeks = #weeks>0": bad(al.active_weeks, (wk > 0).sum(1)),
    "span = last-first": bad(al.activity_span_days, al.last_activity_day - al.first_activity_day),
    "ratio = late/early": bad(al.late_to_early_interactions_ratio, al.late_interactions / al.early_interactions.replace(0, np.nan)),
    "max_daily <= volume": al.max_daily_interactions > al.interaction_volume,
    "active_days <= span+1": al.active_days > al.activity_span_days + 1,
    "late_sub <= submitted": al.late_submission_count > al.submitted_count,
    "median_score == avg_score": bad(al.median_score, al.avg_score),
    "min<=avg<=max score": (al.min_score > al.avg_score + 1e-6) | (al.avg_score > al.max_score + 1e-6),
    "completion = sub_A2/due_A2": bad(al.assessment_completion_rate_Assessment_2,
                                      al.submitted_Assessment_2 / al.assessments_due_Assessment_2.replace(0, np.nan)),
}
res = pd.DataFrame({k: [v[al.split == "train"].mean(), v[al.split == "test"].mean(), v.sum()] for k, v in checks.items()},
                   index=["viol_train", "viol_test", "n"]).T
print(res.round(4).to_string())
print("\nratio when early==0 -> value counts:", al.loc[al.early_interactions == 0, "late_to_early_interactions_ratio"].describe().round(2).to_dict())
r = al.late_to_early_interactions_ratio
print("ratio vs late/(early+1) mismatch:", bad(r, al.late_interactions / (al.early_interactions + 1)).mean().round(4))

header("Interaction trend definition: slope over 4 weeks?")
x = np.arange(4); xc = x - x.mean()
slope = (wk.values * xc).sum(1) / (xc ** 2).sum()
print("trend == OLS slope of weekly counts:", (~bad(al.interaction_trend, pd.Series(slope))).mean().round(4))

fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for i, c in enumerate(["avg_score", "score_Assessment_2", "score_Assessment_1"]):
    for h, col in [(0, "C3"), (1, "C0")]:
        ax[0, i].hist(al.loc[al.has_score == h, c], bins=50, alpha=0.55, label=f"has_score={h}", color=col)
    ax[0, i].set_title(f"{c}: placeholder spike"); ax[0, i].legend()
for i, c in enumerate(["avg_submission_delay", "weighted_score_total", "submission_delay_Assessment_1"]):
    for h, col in [(0, "C3"), (1, "C0")]:
        ax[1, i].hist(al.loc[al.has_score == h, c], bins=50, alpha=0.55, label=f"has_score={h}", color=col)
    ax[1, i].set_title(c); ax[1, i].legend(); ax[1, i].set_yscale("log")
save(fig, D, "placeholder_spikes.png")

fig, ax = plt.subplots(figsize=(8, 5))
res.viol_train.sort_values().plot.barh(ax=ax); ax.set_title("Formula violation rate (train)"); ax.set_xscale("symlog", linthresh=1e-3)
save(fig, D, "formula_violations.png")

header("Formula violators share ONE identical activity block -> median-imputed 'no VLE activity' rows")
ACT = ["interaction_volume", "active_days", "unique_sites", "unique_activity_types", "avg_daily_interactions",
       "max_daily_interactions", "interaction_variability", "first_activity_day", "last_activity_day",
       "week1_interactions", "week2_interactions", "week3_interactions", "week4_interactions", "interaction_trend",
       "early_interactions", "late_interactions", "late_to_early_interactions_ratio",
       "avg_interactions_per_active_day", "active_weeks", "avg_interactions_per_active_week", "activity_span_days"]
viol = pd.Series(checks["volume = sum(weeks)"], index=al.index)
blk = al.loc[viol, ACT]
print("unique activity vectors among violators:", len(blk.drop_duplicates()))
print("that vector:", blk.iloc[0].round(3).to_dict())
print("column medians:", al[ACT].median().round(3).to_dict())
print("min interaction_volume overall:", al.interaction_volume.min(), "-> a genuine zero-activity student never appears")
t = tr.assign(no_activity=viol[al.split == "train"].to_numpy())
print(t.groupby("no_activity")[TARGET].agg(["mean", "size"]).round(4))
print(t.groupby(["no_activity", "has_score", "no_submission_by_cutoff"])[TARGET].agg(["mean", "size"]).round(3))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
g = t.groupby(["no_activity", "has_score"])[TARGET].mean().unstack()
g.plot.bar(ax=ax[0]); ax[0].set_title("Risk by no_activity x has_score"); ax[0].set_ylim(0, 1)
for f, col in [(False, "C0"), (True, "C3")]:
    ax[1].hist(np.log1p(al.loc[viol == f, "interaction_volume"]), bins=60, alpha=0.6, color=col, label=f"no_activity={f}")
ax[1].set_title("log1p(interaction_volume): the imputed block is a single spike"); ax[1].legend(); ax[1].set_yscale("log")
save(fig, D, "no_activity_block.png")
