"""CV helpers + model factories shared by the modelling scripts and the notebook."""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

from src.common import TARGET
from src.prep import CATS

N_FOLDS, SEEDS = 5, (0, 1, 2)


def best_f1(y, p, lo=0.2, hi=0.8):
    ts = np.linspace(lo, hi, 241)
    f = np.array([f1_score(y, p > t) for t in ts])
    return f.max(), ts[f.argmax()]


def folds(strat, seed):
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(strat)), strat))


def Xy(df):
    return df.drop(columns=["id", TARGET], errors="ignore"), (df[TARGET].values if TARGET in df else None)


def fit_predict(kind, params, Xtr, ytr, Xva, yva, Xte=None, seed=0):
    """Train one model with early stopping on (Xva, yva); return val and test probabilities + best iteration."""
    if kind == "lgb":
        m = lgb.LGBMClassifier(**params, random_state=seed, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(200, verbose=False)])
        pr = lambda X: m.predict_proba(X)[:, 1]
        it = m.best_iteration_
    elif kind == "xgb":
        m = xgb.XGBClassifier(**params, random_state=seed, enable_categorical=True, tree_method="hist",
                              early_stopping_rounds=200, eval_metric="logloss")
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        pr = lambda X: m.predict_proba(X)[:, 1]
        it = m.best_iteration
    elif kind == "cat":
        cats = [c for c in CATS if c in Xtr]
        conv = lambda X: X.assign(**{c: X[c].astype(str) for c in cats})
        m = CatBoostClassifier(**params, random_seed=seed, cat_features=cats, verbose=0, allow_writing_files=False,
                               early_stopping_rounds=200, eval_metric="Logloss")
        m.fit(conv(Xtr), ytr, eval_set=(conv(Xva), yva))
        pr = lambda X: m.predict_proba(conv(X))[:, 1]
        it = m.get_best_iteration()
    else:
        raise ValueError(kind)
    return pr(Xva), (pr(Xte) if Xte is not None else None), it


def run_cv(kind, params, X, y, strat, Xte=None, seeds=SEEDS):
    oof_seeds, te_pred, iters = [], [], []
    for s in seeds:
        oof = np.zeros(len(y))
        for trn, val in folds(strat, s):
            pv, pt, it = fit_predict(kind, params, X.iloc[trn], y[trn], X.iloc[val], y[val], Xte, seed=s)
            oof[val] = pv
            iters.append(it)
            if pt is not None:
                te_pred.append(pt)
        oof_seeds.append(oof)
    return dict(oof=np.mean(oof_seeds, 0), oof_seeds=oof_seeds, iters=iters,
                test=np.mean(te_pred, 0) if te_pred else None)


LGB = dict(n_estimators=5000, learning_rate=0.02, num_leaves=31, min_child_samples=40, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, n_jobs=8)
XGB = dict(n_estimators=5000, learning_rate=0.02, max_depth=6, min_child_weight=5, subsample=0.8,
           colsample_bytree=0.5, reg_lambda=1.0, n_jobs=8, max_cat_to_onehot=1)
CAT = dict(iterations=5000, learning_rate=0.04, depth=6, l2_leaf_reg=3, thread_count=8)
