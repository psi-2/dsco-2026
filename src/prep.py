"""Cleaning + feature engineering derived from eda/01-05. Shared by the analysis scripts and the notebook."""
import numpy as np
import pandas as pd

WEEKS = ["week1_interactions", "week2_interactions", "week3_interactions", "week4_interactions"]
ACT = ["interaction_volume", "active_days", "unique_sites", "unique_activity_types", "avg_daily_interactions",
       "max_daily_interactions", "interaction_variability", "first_activity_day", "last_activity_day", *WEEKS,
       "interaction_trend", "early_interactions", "late_interactions", "late_to_early_interactions_ratio",
       "avg_interactions_per_active_day", "active_weeks", "avg_interactions_per_active_week", "activity_span_days"]
SCORE = ["avg_score", "median_score", "max_score", "min_score", "score_std", "score_trend",
         "avg_submission_delay", "median_submission_delay", "max_submission_delay", "min_submission_delay",
         "weighted_score_total", "submitted_count", "late_submission_count"]
A1 = ["score_Assessment_1", "weighted_score_Assessment_1", "submission_delay_Assessment_1"]
A2 = ["score_Assessment_2", "weighted_score_Assessment_2", "submission_delay_Assessment_2"]
# constant (submitted_*), exact copies (median_score, median_submission_delay, avg_daily_interactions)
DROP = ["submitted_Assessment_1", "submitted_Assessment_2", "median_score", "median_submission_delay",
        "avg_daily_interactions"]
IMD = {f"{10 * i}-{10 * (i + 1)}%": i for i in range(10)}
EDU = {"lower than a level": 0, "a level": 1, "he qualification": 2, "post graduate qualification": 3}
AGE = {"0-35": 0, "35-55": 1, "55<=": 2}
CATS = ["code_module", "code_presentation", "cohort", "gender", "region", "highest_education", "imd_band",
        "age_band", "disability"]


def clean(df, no_activity_fill=np.nan):
    d = df.copy()
    # label hygiene: GGG is M07 un-anonymised (eda/02), casing / spacing noise
    d["code_module"] = d.code_module.replace("GGG", "M07")
    d.loc[(d.code_module == "M05") & (d.code_presentation == "P12") & (d.module_presentation_length == 261), "code_module"] = "M07"
    d["highest_education"] = d.highest_education.str.strip().str.lower()
    d["region"] = d.region.str.replace(" ", "").str.capitalize()
    d["cohort"] = d.code_module + "_" + d.code_presentation

    # median-imputed blocks -> explicit flags + NaN (eda/03)
    d["no_activity"] = (~np.isclose(d.interaction_volume, d[WEEKS].sum(1))).astype(int)
    d.loc[d.no_activity == 1, ACT] = no_activity_fill
    d.loc[d.has_score == 0, SCORE] = np.nan
    d.loc[d.assessment_completion_rate_Assessment_1 == 0, A1] = np.nan
    d.loc[d.assessment_completion_rate_Assessment_2 == 0, A2] = np.nan

    # ordinal encodings keep order; the two imd missing tokens behave differently ('-' 0.60 vs '?' 0.34 risk)
    d["imd_num"] = d.imd_band.map(IMD)
    d["edu_num"] = d.highest_education.map(EDU)
    d["age_num"] = d.age_band.map(AGE)
    return d.drop(columns=DROP)


def add_features(d):
    d = d.copy()
    w = d[WEEKS]
    # observed window is day 0..28 (29 days), not 0..27 as documented (eda/06)
    d["days_since_last_activity"] = 28 - d.last_activity_day
    d["week4_share"] = d.week4_interactions / d.interaction_volume
    d["week4_zero"] = (d.week4_interactions == 0).astype(float).where(d.no_activity == 0)
    d["active_day_ratio"] = d.active_days / (29 - d.first_activity_day)
    d["sites_per_day"] = d.unique_sites / d.active_days
    d["inter_per_credit"] = d.interaction_volume / d.studied_credits
    d["late_registration"] = (d.registration_days_from_start > 0).astype(int)
    d["reg_abs_log"] = np.sign(d.registration_days_from_start) * np.log1p(d.registration_days_from_start.abs())
    d["max_week_drop"] = (w.shift(-1, axis=1) - w).iloc[:, :3].min(1)
    d["missed_due"] = d.assessments_due_total * (1 - d.assessment_completion_rate)
    d["score_x_completion"] = d.avg_score.fillna(0) * d.assessment_completion_rate
    # cohort-relative engagement: course designs differ, so rank within module x presentation (unsupervised)
    for c in ["interaction_volume", "active_days", "unique_sites", "last_activity_day", "week4_interactions",
              "avg_score", "registration_days_from_start"]:
        d[f"{c}_cohort_pct"] = d.groupby("cohort")[c].rank(pct=True)
    return d


def prepare(train, test, fe=True, **kw):
    n = len(train)
    al = clean(pd.concat([train, test], ignore_index=True), **kw)
    if fe:
        al = add_features(al)
    for c in CATS:
        al[c] = al[c].astype("category")
    return al.iloc[:n].reset_index(drop=True), al.iloc[n:].reset_index(drop=True)
