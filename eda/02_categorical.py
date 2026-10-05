"""EDA 02: categorical hygiene, target rate per level, GGG mapping, module label consistency."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from src.common import load, outdir, save, header, TARGET

tr, te = load()
D = outdir("eda/02_categorical")
CATS = ["code_module", "code_presentation", "gender", "region", "highest_education",
        "imd_band", "age_band", "disability"]

header("Level sets train vs test (raw strings)")
for c in CATS:
    a, b = set(tr[c]), set(te[c])
    print(f"{c:20s} n_tr={len(a):2d} n_te={len(b):2d} only_test={sorted(b - a)} only_train={sorted(a - b)}")
print("\nhighest_education test counts:", te.highest_education.value_counts().to_dict())
print("region raw levels:", sorted(tr.region.unique()))

header("Target rate per level (train) with Wilson 95% CI")
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for c, ax in zip(CATS, axes.ravel()):
    g = tr.groupby(c)[TARGET].agg(["mean", "size"])
    z = 1.96; p, n = g["mean"], g["size"]
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    g["ci"] = half
    print(f"\n[{c}]\n{g.round(3).T.to_string()}")
    ax.errorbar(range(len(g)), g["mean"], yerr=g["ci"], fmt="o", capsize=3)
    ax.set_xticks(range(len(g)), g.index, rotation=60, ha="right"); ax.axhline(tr[TARGET].mean(), ls="--", c="k")
    ax.set_title(c)
save(fig, D, "target_rate_per_level.png")

header("imd_band: '-' and '?' are two different missing tokens?")
for tok in ["-", "?"]:
    s = tr[tr.imd_band == tok]
    print(f"imd={tok!r}: n={len(s)} risk={s[TARGET].mean():.3f} modules={s.code_module.value_counts(normalize=True).round(2).to_dict()}")
print("risk by module for imd '?':")
print(tr.assign(q=tr.imd_band.eq("?")).groupby(["code_module", "q"])[TARGET].mean().unstack().round(3))

header("Cohort signature: (module, presentation) -> presentation length & assessment layout")
al = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)
sig = ["module_presentation_length", "assessments_due_Assessment_1", "assessments_due_Assessment_2"]
tab = al.groupby(["code_module", "code_presentation"])[sig].agg(lambda s: dict(s.value_counts()))
print(tab.to_string())

header("Module label consistency: rows whose length differs from their cohort's mode")
mode_len = al.groupby(["code_module", "code_presentation"]).module_presentation_length.transform(lambda s: s.mode()[0])
odd = al[al.module_presentation_length != mode_len]
print(odd.groupby(["split", "code_module", "code_presentation", "module_presentation_length"]).size().to_string())
print("ids of odd rows:", odd.id.min(), "-", odd.id.max())

header("GGG mapping: classifier trained on train module labels, predicts GGG rows")
feat = [c for c in tr.columns if c not in (TARGET, "id", "code_module") and tr[c].dtype.kind in "if"]
X = tr[feat].assign(pres=tr.code_presentation.astype("category").cat.codes)
clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, random_state=0)
clf.fit(X, tr.code_module)
g = te[te.code_module == "GGG"]
pred = pd.Series(clf.predict(g[feat].assign(pres=pd.Categorical(g.code_presentation, categories=sorted(tr.code_presentation.unique())).codes)))
print("predicted module for GGG rows:", pred.value_counts().to_dict())
m7 = al[al.code_module.isin(["M07", "GGG"])]
print("activity profile M07 vs GGG (means):")
print(m7.groupby("code_module")[["interaction_volume", "active_days", "unique_sites", "avg_score", "has_score"]].mean().round(2))
print("share of each module in test vs train (GGG merged into M07):")
mod = lambda s: s.replace("GGG", "M07").value_counts(normalize=True)
print(pd.DataFrame({"train": mod(tr.code_module), "test": mod(te.code_module)}).round(4))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
pred.value_counts().plot.bar(ax=ax[0]); ax[0].set_title("LGBM module prediction for test GGG rows")
for m, c in [("M07", "C0"), ("GGG", "C3")]:
    ax[1].hist(np.log1p(m7[m7.code_module == m].interaction_volume), bins=40, alpha=0.5, density=True, label=m, color=c)
ax[1].legend(); ax[1].set_title("log1p(interaction_volume): M07 vs GGG")
save(fig, D, "ggg_mapping.png")
