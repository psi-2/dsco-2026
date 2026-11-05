"""Local figures for the course-threshold CatBoost notebook.

Re-executes the original notebook's code cells (verbatim) to obtain the exact
model/test objects, then builds EDA, OOF-evaluation and post-analysis charts from
train labels only. Writes PNGs + stats.json to outputs/figures/course_gt/.
Run: <py3.12 env>/bin/python notebooks/make_course_gt_figures.py
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SRC_NB = ROOT / "notebooks" / "catboost_course_gt_0_795999_end_to_end.ipynb"
FIG = ROOT / "outputs" / "figures" / "course_gt"
WORK = FIG / "_work"
EXPECTED_SHA = "ae6acd9b1673e7152a61d233bedc05b29464918620414706bc6e2a074a5cea27"

C0, C1, C2, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq", ["#fdf1ea", "#f6b08f", "#eb6834", "#a8401a"])
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "font.size": 10,
})
STATS = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=110)
    plt.close(fig)
    print("saved", name)


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 181)
    scores = np.array([f1_score(y, p >= t) for t in grid])
    i = int(scores.argmax())
    return float(grid[i]), float(scores[i]), grid, scores


# Run the original code cells unchanged to get the exact objects used for submission.
FIG.mkdir(parents=True, exist_ok=True)
WORK.mkdir(exist_ok=True)
for name in ["train.csv", "test.csv"]:
    link = WORK / name
    if not link.exists():
        link.symlink_to(ROOT / "data" / name)
os.chdir(WORK)
cells = {c["id"]: "".join(c["source"]) for c in json.loads(SRC_NB.read_text())["cells"]}
ns = {}
for cid in ["cell-03", "cell-05", "cell-07", "cell-09", "cell-11"]:
    exec(cells[cid], ns)
train, test, X, X_test, y = ns["train"], ns["test"], ns["X"], ns["X_test"], ns["y"]
cat_cols, params = ns["categorical_columns"], ns["MODEL_PARAMS"]
test_course, test_prob, test_label = ns["test_course"], ns["test_probability"], ns["test_label"]
thresholds = ns["COURSE_THRESHOLDS"]
csv = pd.DataFrame({"id": test["id"].to_numpy(), "at_risk": test_label}).to_csv(index=False, lineterminator="\n")
sha = hashlib.sha256(csv.encode()).hexdigest()
# Not an assert: CatBoost output differs across machines; record it so the prose can say so.
STATS["rerun_sha"] = sha
STATS["rerun_matches_notebook"] = sha == EXPECTED_SHA
STATS["rerun_label_counts"] = {str(k): int(v) for k, v in pd.Series(test_label).value_counts().sort_index().items()}
print("re-run sha matches notebook:", sha == EXPECTED_SHA)
train_course = ns["clean_course_groups"](train, ns["known_modules"])
num_cols = [c for c in X.columns if c not in cat_cols]

# 1. Target and module distribution
n0, n1 = int((y == 0).sum()), int((y == 1).sum())
STATS.update(n_train=len(train), n_test=len(test), n_features=X.shape[1], n_cat=len(cat_cols),
             target_counts={"0": n0, "1": n1}, pos_rate=round(n1 / len(y), 4))
mod_tr = X.code_module.value_counts()
mod_te = X_test.code_module.value_counts()
mods = sorted(set(mod_tr.index) | set(mod_te.index))
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 2]})
bars = a.bar(["0 = tidak berisiko", "1 = berisiko"], [n0, n1], color=[C0, C1], width=0.55)
a.bar_label(bars, labels=[f"{n0:,} ({n0/len(y):.1%})", f"{n1:,} ({n1/len(y):.1%})"], padding=3)
a.set_title("Distribusi target at_risk (train)")
a.set_ylabel("Jumlah baris")
a.set_ylim(0, max(n0, n1) * 1.15)
xi = np.arange(len(mods))
a2 = b.bar(xi - 0.2, [mod_tr.get(m, 0) / len(X) for m in mods], 0.38, color=C0, label="train")
b2 = b.bar(xi + 0.2, [mod_te.get(m, 0) / len(X_test) for m in mods], 0.38, color=C1, label="test")
b.set_xticks(xi, mods)
b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
b.set_title("Proporsi baris per code_module: train vs test")
b.legend()
gi = mods.index("ggg") if "ggg" in mods else None
if gi is not None:
    b.annotate("hanya ada di test", (gi + 0.2, mod_te["ggg"] / len(X_test)), xytext=(0, 14),
               textcoords="offset points", ha="center", color=INK2)
save(fig, "fig01_target_module.png")
STATS["module_train"] = mod_tr.to_dict()
STATS["module_test"] = mod_te.to_dict()

# 2. Category label quality (raw vs normalized)
raw_all = pd.concat([train[cat_cols], test[cat_cols]])
norm_all = pd.concat([X[cat_cols], X_test[cat_cols]])
uq = pd.DataFrame({"mentah": raw_all.nunique(), "setelah normalisasi": norm_all.nunique()})
STATS["unique_raw_vs_norm"] = uq.to_dict()
edu = pd.DataFrame({"train": train.highest_education.value_counts(),
                    "test": test.highest_education.value_counts()}).fillna(0).astype(int)
STATS["highest_education_raw"] = edu.to_dict()
reg = pd.concat([train.region, test.region]).value_counts()
STATS["region_raw_labels"] = sorted(reg.index.tolist())
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4))
xi = np.arange(len(uq))
r1 = a.bar(xi - 0.2, uq["mentah"], 0.38, color=MUTED, label="label mentah")
r2 = a.bar(xi + 0.2, uq["setelah normalisasi"], 0.38, color=C0, label="strip + lowercase")
a.bar_label(r1, padding=2, fontsize=8)
a.bar_label(r2, padding=2, fontsize=8)
a.set_xticks(xi, uq.index, rotation=25, ha="right")
a.set_title("Jumlah kategori unik (train + test)")
a.legend()
edu_pct = edu / edu.sum()
xi = np.arange(len(edu_pct))
a.set_ylabel("Kategori unik")
b.barh(xi + 0.2, edu_pct["train"], 0.38, color=C0, label="train")
b.barh(xi - 0.2, edu_pct["test"], 0.38, color=C1, label="test")
b.set_yticks(xi, edu_pct.index)
b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
b.set_title("Label mentah highest_education")
b.legend(loc="lower right")
save(fig, "fig02_category_labels.png")

# 3. Placeholder / missing-information segments
weeks = ["week1_interactions", "week2_interactions", "week3_interactions", "week4_interactions"]
no_act = train.interaction_volume != train[weeks].sum(axis=1)
no_act_te = test.interaction_volume != test[weeks].sum(axis=1)
seg = {
    "aktivitas placeholder": no_act,
    "aktivitas tercatat": ~no_act,
    "has_score = 0": train.has_score == 0,
    "has_score = 1": train.has_score == 1,
    "no_submission_by_cutoff = 1": train.no_submission_by_cutoff == 1,
    "no_submission_by_cutoff = 0": train.no_submission_by_cutoff == 0,
}
seg_df = pd.DataFrame({k: {"n": int(v.sum()), "risk": float(y[v.to_numpy()].mean())} for k, v in seg.items()}).T
STATS["segments"] = seg_df.round(4).to_dict(orient="index")
STATS["no_activity_share"] = {"train": round(float(no_act.mean()), 4), "test": round(float(no_act_te.mean()), 4)}
STATS["no_activity_volume_mode"] = int(train.loc[no_act, "interaction_volume"].mode()[0])
imd = train.groupby("imd_band")[ns["TARGET"]].agg(["mean", "size"]).sort_index()
STATS["imd"] = imd.round(4).to_dict(orient="index")
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6))
cols = [C1 if i % 2 == 0 else C0 for i in range(len(seg_df))]
yy = np.arange(len(seg_df))[::-1]
a.barh(yy, seg_df["risk"], color=cols, height=0.6)
for yv, (k, r) in zip(yy, seg_df.iterrows()):
    a.text(r["risk"] + 0.01, yv, f"{r['risk']:.1%}  (n={int(r['n']):,})", va="center", fontsize=9, color=INK2)
a.set_yticks(yy, seg_df.index)
a.axvline(y.mean(), color=INK2, ls="--", lw=1)
a.set_xlim(0, 1.25)
a.set_xticks(np.arange(0, 1.01, 0.2))
a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
a.set_title("Tingkat at_risk per segmen informasi (train)")
xi = np.arange(len(imd))
colors = [C1 if k in ("-", "?") else C0 for k in imd.index]
b.bar(xi, imd["mean"], color=colors, width=0.65)
for x_, (k, r) in zip(xi, imd.iterrows()):
    b.text(x_, r["mean"] + 0.012, f"{int(r['size'])}", ha="center", fontsize=7.5, color=INK2)
b.set_xticks(xi, imd.index, rotation=40, ha="right")
b.axhline(y.mean(), color=INK2, ls="--", lw=1)
b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
b.set_title("Tingkat at_risk per imd_band (angka = n)")
save(fig, "fig03_placeholder_segments.png")

# 4. Numeric distributions by target
panels = [("active_days", "active_days", None), ("interaction_volume", "log1p(interaction_volume)", np.log1p),
          ("avg_score", "avg_score (has_score = 1)", None), ("assessment_completion_rate", "assessment_completion_rate", None),
          ("registration_days_from_start", "registration_days_from_start", None), ("last_activity_day", "last_activity_day", None)]
fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
for ax, (col, title, fn) in zip(axes.ravel(), panels):
    s = train[col]
    mask = (train.has_score == 1) if col == "avg_score" else pd.Series(True, index=train.index)
    s = s[mask]
    s = fn(s) if fn else s
    bins = np.histogram_bin_edges(s, bins=35)
    for cls, color, lab in [(0, C0, "0 = tidak berisiko"), (1, C1, "1 = berisiko")]:
        ax.hist(s[train.loc[mask, ns["TARGET"]] == cls], bins=bins, density=True, alpha=0.55, color=color, label=lab)
    ax.set_title(title)
    ax.set_yticks([])
axes[0, 0].legend()
save(fig, "fig04_numeric_by_target.png")

# 5. Risk per course (module x presentation)
tr_mod = train_course.str.split("_").str[0]
tr_pres = train_course.str.split("_").str[1]
piv = pd.crosstab(tr_mod, tr_pres, values=y, aggfunc="mean")
cnt = pd.crosstab(tr_mod, tr_pres)
STATS["course_risk"] = {f"{m}_{p}": round(float(piv.loc[m, p]), 4) for m in piv.index for p in piv.columns if not np.isnan(piv.loc[m, p])}
fig, ax = plt.subplots(figsize=(8.5, 5.6))
ax.grid(False)
im = ax.imshow(piv.to_numpy(), cmap=SEQ, vmin=0.3, vmax=0.8, aspect="auto")
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.iat[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.1%}\nn={cnt.iat[i, j]:,}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.62 else INK)
ax.set_xticks(range(piv.shape[1]), piv.columns)
ax.set_yticks(range(piv.shape[0]), piv.index)
ax.set_xlabel("code_presentation")
ax.set_ylabel("code_module")
ax.set_title("Tingkat at_risk per course (train); sel kosong = course tidak ada")
fig.colorbar(im, ax=ax, format=matplotlib.ticker.PercentFormatter(1.0), shrink=0.85)
save(fig, "fig05_course_risk.png")

# 6. Univariate AUC
ua = {}
for c in num_cols:
    s = X[c].astype(float)
    if s.nunique() > 1:
        ua[c] = roc_auc_score(y, s)
ua = pd.Series(ua)
top = (ua - 0.5).abs().sort_values(ascending=False).head(20).index
STATS["univariate_auc_top"] = ua[top].round(4).to_dict()
STATS["constant_numeric"] = [c for c in num_cols if X[c].nunique() <= 1]
fig, ax = plt.subplots(figsize=(10, 6.5))
vals = ua[top]
strength = 0.5 + (vals - 0.5).abs()
yy = np.arange(len(top))[::-1]
ax.barh(yy, strength - 0.5, left=0.5, color=[C1 if v > 0.5 else C0 for v in vals], height=0.65)
for yv, s_ in zip(yy, strength):
    ax.text(s_ + 0.003, yv, f"{s_:.3f}", va="center", fontsize=8.5, color=INK2)
ax.set_yticks(yy, top)
ax.set_xlim(0.5, strength.max() + 0.05)
ax.set_xlabel("max(AUC, 1 - AUC) univariat terhadap at_risk")
ax.set_title("20 fitur numerik dengan daya pisah univariat tertinggi")
ax.legend(handles=[matplotlib.patches.Patch(color=C1, label="nilai lebih tinggi -> lebih berisiko"),
                   matplotlib.patches.Patch(color=C0, label="nilai lebih rendah -> lebih berisiko")], loc="lower right")
save(fig, "fig06_univariate_auc.png")

# 7. Train vs test drift: KS + adversarial AUC
ks = pd.Series({c: ks_2samp(X[c], X_test[c]).statistic for c in num_cols}).sort_values(ascending=False)
STATS["ks_max"] = {"feature": ks.index[0], "value": round(float(ks.iloc[0]), 4)}


def adversarial_auc(a_frame, b_frame):
    d = pd.concat([a_frame, b_frame], ignore_index=True)
    lab = np.r_[np.zeros(len(a_frame)), np.ones(len(b_frame))]
    enc = d.copy()
    enc[cat_cols] = OrdinalEncoder().fit_transform(enc[cat_cols])
    oof = np.zeros(len(d))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(enc, lab):
        m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0)
        m.fit(enc.iloc[tr], lab[tr], categorical_feature=cat_cols)
        oof[va] = m.predict_proba(enc.iloc[va])[:, 1]
    return float(roc_auc_score(lab, oof))


X_test_routed = X_test.copy()
X_test_routed["code_module"] = test_course.str.split("_").str[0].to_numpy()
adv_raw = adversarial_auc(X, X_test)
adv_routed = adversarial_auc(X, X_test_routed)
STATS["adversarial_auc"] = {"model_features": round(adv_raw, 4), "module_routed": round(adv_routed, 4)}
dups = int(train.drop(columns=["id", ns["TARGET"]]).duplicated(keep=False).sum())
STATS["exact_duplicate_rows_train"] = dups
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2, 1]})
k15 = ks.head(15)
yy = np.arange(len(k15))[::-1]
a.barh(yy, k15.values, color=C0, height=0.6)
a.set_yticks(yy, k15.index)
a.set_xlabel("Statistik KS train vs test")
a.set_title("15 fitur numerik dengan statistik KS terbesar")
bars = b.bar(["fitur model\n(ggg apa adanya)", "code_module\nsetelah routing"], [adv_raw, adv_routed], color=[C1, C0], width=0.55)
b.bar_label(bars, fmt="%.3f", padding=3)
b.axhline(0.5, color=INK2, ls="--", lw=1)
b.set_ylim(0, 1)
b.set_title("Adversarial validation AUC")
save(fig, "fig07_train_test_drift.png")

# 8. Course routing in test
mod_before = X_test.code_module
mod_after = test_course.str.split("_").str[0]
changed = mod_before.to_numpy() != mod_after.to_numpy()
STATS["routing"] = {
    "ggg_rows": int((mod_before == "ggg").sum()),
    "ggg_to": mod_after[mod_before == "ggg"].value_counts().to_dict(),
    "isolated_run_rows": int((changed & (mod_before != "ggg").to_numpy()).sum()),
    "isolated_run_detail": pd.Series(list(zip(mod_before[changed & (mod_before != "ggg").to_numpy()],
                                              mod_after[changed & (mod_before != "ggg").to_numpy()]))).astype(str).value_counts().to_dict(),
}
known = mod_before.where(mod_before != "ggg")
left, right = known.ffill(), known.bfill()
votes = left[(mod_before == "ggg") & (left == right)].value_counts()
STATS["routing"]["ggg_neighbour_votes"] = votes.to_dict()
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [2, 1]})
order = sorted(set(mod_before) | set(mod_after))
xi = np.arange(len(order))
b1 = a.bar(xi - 0.2, [int((mod_before == m).sum()) for m in order], 0.38, color=MUTED, label="code_module mentah")
b2 = a.bar(xi + 0.2, [int((mod_after == m).sum()) for m in order], 0.38, color=C0, label="module setelah routing")
a.bar_label(b1, padding=2, fontsize=8)
a.bar_label(b2, padding=2, fontsize=8)
a.set_xticks(xi, order)
a.set_title("Jumlah baris test per module sebelum dan sesudah routing")
a.legend()
b.grid(False)
for lab_, color_, yv in [("m07", C0, 1), ("ggg", C1, 0)]:
    pos = np.flatnonzero((mod_before == lab_).to_numpy())
    b.vlines(pos, yv - 0.35, yv + 0.35, color=color_, lw=0.6)
span = np.flatnonzero(mod_before.isin(["m07", "ggg"]).to_numpy())
b.set_xlim(span.min() - 20, span.max() + 20)
b.set_yticks([0, 1], ["ggg", "m07"])
b.set_xlabel("Posisi baris dalam test.csv")
b.set_title("Baris ggg berselang-seling dengan m07")
save(fig, "fig08_course_routing.png")

# 9. Model selection with 5-fold OOF (train labels only)
skf = StratifiedKFold(5, shuffle=True, random_state=params["random_seed"])
folds = list(skf.split(X, y))
Xo = X.copy()
Xo[cat_cols] = OrdinalEncoder().fit_transform(Xo[cat_cols])
models = {
    "Logistic Regression": lambda: make_pipeline(
        ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)], remainder=StandardScaler()),
        LogisticRegression(max_iter=2000, C=0.5)),
    "Random Forest": lambda: RandomForestClassifier(400, min_samples_leaf=5, n_jobs=8, random_state=0),
    "XGBoost": lambda: XGBClassifier(n_estimators=345, max_depth=6, learning_rate=0.05, n_jobs=8, random_state=0),
    "LightGBM": lambda: LGBMClassifier(n_estimators=345, learning_rate=0.05, num_leaves=31, n_jobs=8, verbose=-1, random_state=0),
    "CatBoost": None,
}
oofs, results = {}, {}
for name, make in models.items():
    t0 = time.monotonic()
    oof = np.zeros(len(y))
    for tr, va in folds:
        if name == "CatBoost":
            m = CatBoostClassifier(**params, cat_features=cat_cols)
            m.fit(X.iloc[tr], y[tr])
            oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        elif name == "Logistic Regression":
            m = make()
            m.fit(X.iloc[tr], y[tr])
            oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        else:
            m = make()
            m.fit(Xo.iloc[tr], y[tr])
            oof[va] = m.predict_proba(Xo.iloc[va])[:, 1]
    t_best, f_best, _, _ = best_threshold(y, oof)
    oofs[name] = oof
    results[name] = {"auc": roc_auc_score(y, oof), "f1_05": f1_score(y, oof >= 0.5), "f1_best": f_best,
                     "t_best": t_best, "seconds": time.monotonic() - t0}
    print(name, {k: round(v, 4) for k, v in results[name].items()})
STATS["model_compare"] = {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in results.items()}
res = pd.DataFrame(results).T
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6))
yy = np.arange(len(res))[::-1]
a.barh(yy, res["auc"], color=[C1 if n == "CatBoost" else C0 for n in res.index], height=0.6)
for yv, v in zip(yy, res["auc"]):
    a.text(v + 0.001, yv, f"{v:.4f}", va="center", fontsize=9, color=INK2)
a.set_yticks(yy, res.index)
a.set_xlim(res["auc"].min() - 0.02, res["auc"].max() + 0.012)
a.set_title("ROC-AUC out-of-fold (5-fold)")
w = 0.38
b.barh(yy + w / 2, res["f1_05"], w, color=MUTED, label="threshold 0,5")
b.barh(yy - w / 2, res["f1_best"], w, color=C0, label="threshold optimal OOF")
for yv, v1, v2 in zip(yy, res["f1_05"], res["f1_best"]):
    b.text(v1 + 0.001, yv + w / 2, f"{v1:.4f}", va="center", fontsize=8, color=INK2)
    b.text(v2 + 0.001, yv - w / 2, f"{v2:.4f}", va="center", fontsize=8, color=INK2)
b.set_yticks(yy, res.index)
b.set_xlim(min(res["f1_05"].min(), res["f1_best"].min()) - 0.02, res["f1_best"].max() + 0.015)
b.set_title("F1 kelas 1 out-of-fold")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncols=2)
save(fig, "fig09_model_compare.png")

# 10. CatBoost OOF evaluation
oof = oofs["CatBoost"]
t_best, f_best, grid, f1s = best_threshold(y, oof)
prec_g = np.array([((oof >= t) & (y == 1)).sum() / max((oof >= t).sum(), 1) for t in grid])
rec_g = np.array([((oof >= t) & (y == 1)).sum() / (y == 1).sum() for t in grid])
fpr, tpr, _ = roc_curve(y, oof)
pr, rc, _ = precision_recall_curve(y, oof)
cm = confusion_matrix(y, oof >= t_best)
STATS["cat_oof"] = {"auc": round(roc_auc_score(y, oof), 4), "pr_auc": round(auc(rc, pr), 4),
                    "t_best": round(t_best, 3), "f1_best": round(f_best, 4), "f1_05": round(f1_score(y, oof >= 0.5), 4),
                    "cm": cm.tolist()}
fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
ax = axes[0, 0]
ax.plot(fpr, tpr, color=C0, lw=2)
ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
ax.set_title(f"Kurva ROC (AUC = {STATS['cat_oof']['auc']:.4f})")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax = axes[0, 1]
ax.plot(rc, pr, color=C0, lw=2)
ax.axhline(y.mean(), color=MUTED, ls="--", lw=1)
ax.set_title(f"Kurva precision-recall (AUC = {STATS['cat_oof']['pr_auc']:.4f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax = axes[1, 0]
ax.plot(grid, f1s, color=C1, lw=2, label="F1")
ax.plot(grid, prec_g, color=C0, lw=2, label="precision")
ax.plot(grid, rec_g, color=C2, lw=2, label="recall")
ax.axvline(t_best, color=INK2, ls="--", lw=1)
ax.axvline(0.5, color=MUTED, ls=":", lw=1)
ax.annotate(f"optimal {t_best:.3f}\nF1 {f_best:.4f}", (t_best, f_best), xytext=(-95, 30), textcoords="offset points", color=INK2)
ax.set_xlabel("Threshold global")
ax.set_title("Precision, recall, dan F1 terhadap threshold")
ax.legend(loc="lower left")
ax = axes[1, 1]
ax.grid(False)
cmn = cm / cm.sum(axis=1, keepdims=True)
ax.imshow(cmn, cmap=LinearSegmentedColormap.from_list("b", ["#eef4fc", C0]), vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cmn[i, j]:.1%}\n({cm[i, j]:,})", ha="center", va="center",
                color="white" if cmn[i, j] > 0.5 else INK, fontsize=11)
ax.set_xticks([0, 1], ["prediksi 0", "prediksi 1"])
ax.set_yticks([0, 1], ["label 0", "label 1"])
ax.set_title(f"Confusion matrix OOF (threshold {t_best:.3f})")
save(fig, "fig10_catboost_oof_eval.png")

# 11. Validation AUC vs iterations
curves = []
for tr, va in folds:
    p = dict(params, iterations=800)
    m = CatBoostClassifier(**p, cat_features=cat_cols)
    m.fit(X.iloc[tr], y[tr], eval_set=(X.iloc[va], y[va]), use_best_model=False)
    curves.append(m.get_evals_result()["validation"]["AUC"])
curves = np.array(curves)
mean_c = curves.mean(axis=0)
STATS["iter_curve"] = {"auc_at_345": round(float(mean_c[344]), 4), "best_iter": int(mean_c.argmax() + 1),
                       "best_auc": round(float(mean_c.max()), 4), "auc_at_100": round(float(mean_c[99]), 4),
                       "auc_at_800": round(float(mean_c[-1]), 4)}
fig, ax = plt.subplots(figsize=(10, 4.4))
it = np.arange(1, curves.shape[1] + 1)
for c in curves:
    ax.plot(it, c, color=MUTED, lw=0.8, alpha=0.7)
ax.plot(it, mean_c, color=C0, lw=2, label="rata-rata 5 fold")
ax.axvline(345, color=C1, ls="--", lw=1.4, label="iterations = 345")
ax.set_ylim(mean_c[30] - 0.005, curves.max() + 0.002)
ax.set_xlabel("Iterasi")
ax.set_ylabel("AUC validasi")
ax.set_title("AUC validasi CatBoost terhadap jumlah iterasi (garis abu-abu = tiap fold)")
ax.legend(loc="lower right")
save(fig, "fig11_iterations.png")

# 12. Feature importance of the final model
imp = pd.Series(ns["model"].get_feature_importance(), index=X.columns).sort_values(ascending=False)
STATS["importance_top"] = imp.head(15).round(3).to_dict()
top = imp.head(20)
fig, ax = plt.subplots(figsize=(10, 6.5))
yy = np.arange(len(top))[::-1]
ax.barh(yy, top.values, color=[C1 if c in cat_cols else C0 for c in top.index], height=0.65)
for yv, v in zip(yy, top.values):
    ax.text(v + 0.2, yv, f"{v:.1f}", va="center", fontsize=8.5, color=INK2)
ax.set_yticks(yy, top.index)
ax.set_xlabel("PredictionValuesChange (%)")
ax.set_title("20 fitur terpenting model CatBoost final")
ax.legend(handles=[matplotlib.patches.Patch(color=C0, label="numerik"),
                   matplotlib.patches.Patch(color=C1, label="kategorikal")], loc="lower right")
save(fig, "fig12_feature_importance.png")

# 13. Course thresholds vs train-OOF reference
courses = sorted(thresholds)
oof_t = {}
for c in courses:
    mk = (train_course == c).to_numpy()
    oof_t[c] = best_threshold(y[mk], oof[mk])[0] if mk.sum() > 30 and len(set(y[mk])) == 2 else np.nan
STATS["oof_course_thresholds"] = {c: round(v, 3) for c, v in oof_t.items()}
STATS["threshold_summary"] = {"min": round(min(thresholds.values()), 4), "max": round(max(thresholds.values()), 4),
                              "median": round(float(np.median(list(thresholds.values()))), 4)}
fig, ax = plt.subplots(figsize=(12, 5))
xi = np.arange(len(courses))
for x_, c in zip(xi, courses):
    ax.plot([x_, x_], [thresholds[c], oof_t[c]], color=GRID, lw=2.5, zorder=1)
ax.scatter(xi, [thresholds[c] for c in courses], s=60, color=C1, zorder=3, label="COURSE_THRESHOLDS (dipakai submission)")
ax.scatter(xi, [oof_t[c] for c in courses], s=60, color=C0, marker="D", zorder=3, label="threshold optimal OOF train (pembanding)")
ax.axhline(t_best, color=INK2, ls="--", lw=1, label=f"threshold global OOF {t_best:.3f}")
ax.axhline(0.5, color=MUTED, ls=":", lw=1, label="threshold default 0,5")
ax.set_xticks(xi, courses, rotation=50, ha="right")
ax.set_ylabel("Threshold probabilitas")
ax.set_title("Threshold per course")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=4, fontsize=8.5)
save(fig, "fig13_course_thresholds.png")

# 14. Test predictions per course
STATS["test_pred_counts"] = {str(k): int(v) for k, v in pd.Series(test_label).value_counts().sort_index().items()}
STATS["test_pos_rate"] = round(float(test_label.mean()), 4)
tdf = pd.DataFrame({"course": test_course.to_numpy(), "p": test_prob, "lab": test_label})
pos_rate = tdf.groupby("course")["lab"].mean()
tr_rate = pd.Series(y, index=train_course.to_numpy()).groupby(level=0).mean()
global_rate = (test_prob >= t_best).mean()
STATS["test_pos_rate_global_oof_threshold"] = round(float(global_rate), 4)
is_ggg = (X_test.code_module == "ggg").to_numpy()
is_m07 = test_course.str.startswith("m07").to_numpy() & ~is_ggg
X_fix = X_test.copy()
X_fix.loc[is_ggg, "code_module"] = "m07"
STATS["ggg_effect"] = {
    "ggg_mean_p": round(float(test_prob[is_ggg].mean()), 4), "ggg_pos_rate": round(float(test_label[is_ggg].mean()), 4),
    "m07_raw_mean_p": round(float(test_prob[is_m07].mean()), 4), "m07_raw_pos_rate": round(float(test_label[is_m07].mean()), 4),
    "ggg_mean_p_if_m07": round(float(ns["model"].predict_proba(X_fix)[is_ggg, 1].mean()), 4),
}
STATS["test_pos_rate_by_course"] = pos_rate.round(4).to_dict()
fig, (a, b) = plt.subplots(2, 1, figsize=(13, 9))
data = [tdf.loc[tdf.course == c, "p"].to_numpy() for c in courses]
bp = a.boxplot(data, positions=xi, widths=0.55, patch_artist=True, showfliers=False)
for box in bp["boxes"]:
    box.set(facecolor="#d7e6f8", edgecolor=C0)
for med in bp["medians"]:
    med.set(color=C0, lw=2)
a.scatter(xi, [thresholds[c] for c in courses], marker="D", color=C1, zorder=3, label="threshold course")
a.set_xticks(xi, courses, rotation=50, ha="right")
a.set_ylabel("Probabilitas at_risk")
a.set_title("Distribusi probabilitas test per course dan threshold yang dipakai")
a.legend(loc="upper left")
b.scatter(xi, [tr_rate.get(c, np.nan) for c in courses], s=55, color=C0, label="tingkat at_risk train")
b.scatter(xi, [pos_rate[c] for c in courses], s=55, color=C1, marker="D", label="proporsi prediksi 1 test")
b.set_xticks(xi, courses, rotation=50, ha="right")
b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
b.set_title("Proporsi kelas positif per course: label train vs prediksi test")
b.legend(loc="upper left")
save(fig, "fig14_test_predictions.png")

# 15. OOF error analysis by segment and module
active_ok = (~no_act) & (train.no_submission_by_cutoff == 0)
segs = {"aktivitas placeholder": no_act, "ada missed submission": (~no_act) & (train.no_submission_by_cutoff == 1),
        "aktif, tanpa missed submission": active_ok}
seg_res = {}
for k, mk in segs.items():
    mk = mk.to_numpy()
    seg_res[k] = {"n": int(mk.sum()), "f1": f1_score(y[mk], oof[mk] >= t_best),
                  "auc": roc_auc_score(y[mk], oof[mk]) if len(set(y[mk])) == 2 else np.nan,
                  "risk": float(y[mk].mean())}
mod_res = {}
for mname in sorted(tr_mod.unique()):
    mk = (tr_mod == mname).to_numpy()
    mod_res[mname] = {"n": int(mk.sum()), "f1": f1_score(y[mk], oof[mk] >= t_best), "auc": roc_auc_score(y[mk], oof[mk])}
STATS["oof_segments"] = {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in seg_res.items()}
STATS["oof_modules"] = {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in mod_res.items()}
sr, mr = pd.DataFrame(seg_res).T, pd.DataFrame(mod_res).T
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})
yy = np.arange(len(sr))[::-1]
a.barh(yy, sr["f1"], color=C0, height=0.6)
for yv, (k, r) in zip(yy, sr.iterrows()):
    a.text(r["f1"] + 0.01, yv, f"F1 {r['f1']:.3f} | AUC {r['auc']:.3f}\nn={int(r['n']):,}", va="center", fontsize=8.5, color=INK2)
a.set_yticks(yy, sr.index)
a.set_xlim(0, 1.45)
a.set_title("F1 OOF per segmen (threshold global)")
xi2 = np.arange(len(mr))
a2 = b.bar(xi2 - 0.2, mr["f1"], 0.38, color=C0, label="F1")
b2 = b.bar(xi2 + 0.2, mr["auc"], 0.38, color=C1, label="AUC")
b.bar_label(a2, fmt="%.3f", padding=2, fontsize=7.5)
b.bar_label(b2, fmt="%.3f", padding=2, fontsize=7.5)
b.set_xticks(xi2, mr.index)
b.set_ylim(0.5, 1.0)
b.set_title("F1 dan AUC OOF per module")
b.legend(loc="upper right", ncols=2)
save(fig, "fig15_oof_error_analysis.png")

(FIG / "stats.json").write_text(json.dumps(STATS, indent=2, default=float), encoding="utf-8")
print("stats written")
