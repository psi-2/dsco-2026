from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import warnings; warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
TARGET = "at_risk"
SEED = 42

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def load():
    return pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")


def outdir(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(fig, d, name):
    fig.tight_layout()
    fig.savefig(d / name, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {d.relative_to(ROOT) / name}")


def header(t):
    print(f"\n{'=' * 80}\n{t}\n{'=' * 80}")
