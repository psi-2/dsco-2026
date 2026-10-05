"""EDA 11: Optuna tuning per GBDT on 5-fold (seed 0), objective = OOF ROC-AUC (smooth, threshold-free).
F1 is reported for the best params but never optimised directly (too noisy -> overfits CV)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import json
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
from src.common import load, outdir, header, TARGET
from src.prep import prepare
from src.modeling import run_cv, best_f1, Xy, LGB, XGB, CAT

optuna.logging.set_verbosity(optuna.logging.WARNING)
kind = sys.argv[1]
n_trials = int(sys.argv[2]) if len(sys.argv) > 2 else 40
tr, te = load()
D = outdir("eda/11_tune")
ctr, _ = prepare(tr, te)
X, y = Xy(ctr)
strat = ctr.cohort.astype(str) + "_" + ctr[TARGET].astype(str)


def space(t):
    if kind == "lgb":
        return {**LGB, "learning_rate": 0.03, "num_leaves": t.suggest_int("num_leaves", 8, 128, log=True),
                "min_child_samples": t.suggest_int("min_child_samples", 10, 300, log=True),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.2, 0.9),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True),
                "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "min_split_gain": t.suggest_float("min_split_gain", 0, 1),
                "cat_smooth": t.suggest_float("cat_smooth", 1, 100, log=True)}
    if kind == "xgb":
        return {**XGB, "learning_rate": 0.03, "max_depth": t.suggest_int("max_depth", 3, 9),
                "min_child_weight": t.suggest_float("min_child_weight", 1, 100, log=True),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.2, 0.9),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True),
                "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "gamma": t.suggest_float("gamma", 0, 2)}
    return {**CAT, "learning_rate": 0.06, "depth": t.suggest_int("depth", 4, 9),
            "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 0.5, 30, log=True),
            "random_strength": t.suggest_float("random_strength", 0.1, 10, log=True),
            "bagging_temperature": t.suggest_float("bagging_temperature", 0, 3),
            "border_count": t.suggest_categorical("border_count", [128, 254])}


def objective(t):
    r = run_cv(kind, space(t), X, y, strat, seeds=(0,))
    t.set_user_attr("iters", int(np.median(r["iters"])))
    return roc_auc_score(y, r["oof"])


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
base = run_cv(kind, {"lgb": LGB, "xgb": XGB, "cat": CAT}[kind], X, y, strat, seeds=(0,))
print(f"[{kind}] default params seed-0 AUC {roc_auc_score(y, base['oof']):.4f} F1 {best_f1(y, base['oof'])[0]:.4f}")
study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
header(f"{kind}: best AUC {study.best_value:.4f} after {n_trials} trials")
print(json.dumps(study.best_params, indent=1))
top = study.trials_dataframe().sort_values("value", ascending=False).head(8)
print(top[["number", "value", "user_attrs_iters"]].to_string(index=False))
best = space(optuna.trial.FixedTrial(study.best_params))
r = run_cv(kind, best, X, y, strat)
print(f"best params, 3 seeds: AUC {roc_auc_score(y, r['oof']):.4f} F1 {best_f1(y, r['oof'])[0]:.4f}")
(D / f"{kind}.json").write_text(json.dumps(best, indent=1))
fig = optuna.visualization.matplotlib.plot_optimization_history(study).figure
fig.savefig(D / f"{kind}_history.png", bbox_inches="tight"); print(f"[fig] outputs/eda/11_tune/{kind}_history.png")
