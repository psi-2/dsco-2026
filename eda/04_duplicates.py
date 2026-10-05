"""EDA 04: exact / feature duplicates, label conflicts, train-test overlap, repeated-student signatures."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.common import load, outdir, save, header, TARGET

tr, te = load()
D = outdir("eda/04_duplicates")
tr["highest_education"] = tr.highest_education.str.replace("A level", "A Level")
te["highest_education"] = te.highest_education.str.replace("A level", "A Level")
te["code_module"] = te.code_module.replace("GGG", "M07")
FEAT = [c for c in tr.columns if c not in ("id", TARGET)]

header("Exact duplicates on all features (id excluded)")
dup_all = tr.duplicated(FEAT, keep=False)
print(f"train rows in a duplicate group: {dup_all.sum()} ({dup_all.mean():.2%})")
g = tr[dup_all].groupby(FEAT, dropna=False)[TARGET].agg(["size", "mean"])
print(f"duplicate groups: {len(g)}, conflicting-label groups: {((g['mean'] > 0) & (g['mean'] < 1)).sum()}")
print(g["size"].value_counts().sort_index().to_dict())

header("Train-test exact feature overlap")
key = lambda d: pd.util.hash_pandas_object(d[FEAT], index=False)
ktr, kte = key(tr), key(te)
inter = kte.isin(set(ktr))
print(f"test rows with an identical train row: {inter.sum()} ({inter.mean():.2%})")
lab = tr.assign(k=ktr).groupby("k")[TARGET].mean()
m = kte[inter].map(lab)
print("label purity of matched train groups:", m.round(2).value_counts().to_dict())

header("Duplicates on the BEHAVIOURAL block only (activity + assessment, no demographics)")
BEH = [c for c in FEAT if c not in ("gender", "region", "highest_education", "imd_band", "age_band",
                                    "disability", "num_of_prev_attempts", "studied_credits",
                                    "registration_days_from_start")]
db = tr.duplicated(BEH, keep=False)
gb = tr[db].groupby(BEH, dropna=False)[TARGET].agg(["size", "mean"])
print(f"rows: {db.sum()} ({db.mean():.2%}), groups: {len(gb)}, largest groups:")
top = gb.sort_values("size", ascending=False).head(8).reset_index()
print(top[["code_module", "code_presentation", "has_score", "interaction_volume", "size", "mean"]].round(3).to_string(index=False))
print(f"share of behavioural-dup rows that carry the imputed activity block (volume=182, active_days=10): {tr[db].eval('interaction_volume==182 and active_days==10').mean():.3f}")
print("test share of the same block:", te.eval("interaction_volume==182 and active_days==10 and week1_interactions==36").mean().round(4))

header("Repeated students? Same demographic signature within module across presentations with prev_attempts>0")
SIG = ["code_module", "gender", "region", "highest_education", "imd_band", "age_band", "disability"]
al = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)
cnt = al.groupby(SIG).size()
print("signature group sizes (quantiles):", cnt.quantile([.5, .9, .99, 1]).to_dict())
print("unique signatures:", len(cnt), "of", len(al), "rows -> too coarse to link students; no reliable student id")
print("risk by num_of_prev_attempts:", tr.groupby("num_of_prev_attempts")[TARGET].agg(["mean", "size"]).round(3).T.to_string())

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
g["size"].value_counts().sort_index().plot.bar(ax=ax[0], logy=True); ax[0].set_title("Full-feature duplicate group sizes")
ax[1].hist(g["mean"], bins=11); ax[1].set_title("Label mean inside duplicate groups (0/1 = pure)")
gb.sort_values("size", ascending=False).head(15)["mean"].plot.bar(ax=ax[2]); ax[2].set_title("Risk of the 15 largest behavioural-dup groups")
save(fig, D, "duplicates.png")
