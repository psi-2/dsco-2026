"""EDA 01: shape, target balance, dtypes, missing tokens, constant columns, id ordering."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.common import load, outdir, save, header, TARGET

tr, te = load()
D = outdir("eda/01_overview")

header("Shapes / target")
print("train", tr.shape, "test", te.shape, "total", len(tr) + len(te))
print(tr[TARGET].value_counts().rename("n").to_frame().assign(pct=lambda d: d.n / d.n.sum()).round(4))

header("dtypes / cardinality / hidden missing tokens")
TOKENS = ["-", "?", "", " "]
rows = []
for c in tr.columns.drop(TARGET):
    s, t = tr[c], te[c]
    tok_tr = s.astype(str).isin(TOKENS).mean()
    tok_te = t.astype(str).isin(TOKENS).mean()
    rows.append((c, str(s.dtype), s.nunique(), s.isna().mean(), tok_tr, tok_te))
info = pd.DataFrame(rows, columns=["col", "dtype", "nuniq", "nan_tr", "tok_tr", "tok_te"])
print(info[info.tok_tr.gt(0) | info.tok_te.gt(0)].round(4).to_string(index=False))

header("Constant / near-constant columns (top value share)")
top = {c: tr[c].value_counts(normalize=True).iloc[0] for c in tr.columns.drop([TARGET, "id"])}
top = pd.Series(top).sort_values(ascending=False)
print(top[top > 0.80].round(4).to_string())

header("ID ordering: train ids 1..N, test ids continue after train?")
print(f"train id [{tr.id.min()}, {tr.id.max()}]  test id [{te.id.min()}, {te.id.max()}]")
print("missing ids inside train range:", sorted(set(range(1, tr.id.max() + 1)) - set(tr.id)))
dec = pd.qcut(tr.id, 20, labels=False)
by = tr.groupby(dec).agg(target=(TARGET, "mean"), top_module=("code_module", lambda s: s.mode()[0]))
print(by.T.to_string())

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
tr[TARGET].value_counts().sort_index().plot.bar(ax=ax[0], color=["#4C78A8", "#E45756"])
ax[0].set_title("Target distribution (train)")
for i, v in enumerate(tr[TARGET].value_counts().sort_index()):
    ax[0].text(i, v, f"{v} ({v / len(tr):.1%})", ha="center", va="bottom")
codes = {m: i for i, m in enumerate(sorted(pd.concat([tr, te]).code_module.unique()))}
ax[1].scatter(tr.id, tr.code_module.map(codes), s=1, alpha=0.3, label="train")
ax[1].scatter(te.id, te.code_module.map(codes), s=1, alpha=0.3, c="r", label="test")
ax[1].set_yticks(list(codes.values()), list(codes.keys())); ax[1].set_title("code_module vs id"); ax[1].legend()
by.target.plot(ax=ax[2], marker="o"); ax[2].axhline(tr[TARGET].mean(), ls="--", c="k")
ax[2].set_title("Target rate across id ventiles"); ax[2].set_xlabel("id ventile")
save(fig, D, "overview.png")
