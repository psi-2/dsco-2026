"""Fold-local features and nested evaluation; no historical predictions or GT inputs."""
from pathlib import Path
import hashlib
import json
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier

WEEKS = [f'week{i}_interactions' for i in range(1, 5)]
ACT = ['interaction_volume', 'active_days', 'unique_sites', 'unique_activity_types',
       'avg_daily_interactions', 'max_daily_interactions', 'interaction_variability',
       'first_activity_day', 'last_activity_day', *WEEKS, 'interaction_trend',
       'early_interactions', 'late_interactions', 'late_to_early_interactions_ratio',
       'avg_interactions_per_active_day', 'active_weeks',
       'avg_interactions_per_active_week', 'activity_span_days']
SCORES = ['avg_score','median_score','max_score','min_score','score_std','score_trend']
RANKS = ['interaction_volume','active_days','unique_sites','last_activity_day',
         'week4_interactions','avg_score','registration_days_from_start']


def normalize(df):
    d = df.drop(columns=['id', 'at_risk'], errors='ignore').copy()
    for c in d.select_dtypes(exclude='number'):
        d[c] = d[c].fillna('<missing>').astype(str).str.strip().str.lower()
    d['region'] = d.region.str.replace(' ', '', regex=False)
    # Feature-only structural repairs documented by eda/02; no test target involved.
    d['code_module'] = d.code_module.replace('ggg', 'm07')
    odd = d.code_module.eq('m05') & d.code_presentation.eq('p12') & d.module_presentation_length.eq(261)
    d.loc[odd, 'code_module'] = 'm07'
    return d


def features(df, mode='clean'):
    d = normalize(df)
    if mode == 'raw':
        return d
    d['cohort'] = d.code_module + '_' + d.code_presentation
    missing = ~np.isclose(d.interaction_volume, d[WEEKS].sum(axis=1))
    d['no_activity'] = missing.astype(int)
    d.loc[missing, ACT] = np.nan
    d.loc[d.has_score.eq(0), SCORES] = np.nan
    # Preserve submission delays/counts: submissions can exist without a graded score.
    for a in [1, 2]:
        cols = [f'score_Assessment_{a}', f'weighted_score_Assessment_{a}',
                f'submission_delay_Assessment_{a}']
        d.loc[d[f'assessment_completion_rate_Assessment_{a}'].eq(0), cols] = np.nan
    d['days_since_last_activity'] = 28 - d.last_activity_day
    d['active_day_ratio'] = d.active_days / (29 - d.first_activity_day)
    d['week4_share'] = d.week4_interactions / d.interaction_volume
    d['sites_per_day'] = d.unique_sites / d.active_days
    d['inter_per_credit'] = d.interaction_volume / d.studied_credits
    d['missed_due'] = d.assessments_due_total * (1 - d.assessment_completion_rate)
    if mode in ('motif', 'motif_rank'):
        w = d[WEEKS].to_numpy(float)
        logw = np.log1p(w)
        on = w > 0
        valid = ~missing
        pattern = (on * np.array([8, 4, 2, 1])).sum(axis=1)
        d['activity_motif'] = pd.Series(pattern, index=d.index).astype(str).where(valid, '<missing>')
        delta = np.diff(logw, axis=1)
        for i in range(3):
            d[f'log_change_{i+1}_{i+2}'] = delta[:, i]
            d[f'off_transition_{i+1}'] = (on[:, i] & ~on[:, i+1]).astype(float)
            d[f'on_transition_{i+1}'] = (~on[:, i] & on[:, i+1]).astype(float)
            d.loc[missing, [f'off_transition_{i+1}', f'on_transition_{i+1}']] = np.nan
        d['log_acceleration'] = delta[:, 2] - delta[:, 0]
        d['log_trend'] = logw @ np.array([-.3, -.1, .1, .3])
        d['engagement_entropy'] = -(np.nan_to_num(w / w.sum(axis=1, keepdims=True)) *
                                    np.log(np.maximum(w / w.sum(axis=1, keepdims=True), 1e-12))).sum(axis=1)
        d['log_recent_vs_past'] = logw[:, 3] - logw[:, :3].mean(axis=1)
        d['weeks_declining'] = (delta < 0).sum(axis=1).astype(float)
        d.loc[missing, 'weeks_declining'] = np.nan
    return d.replace([np.inf, -np.inf], np.nan)


class FoldFeatures:
    def __init__(self, mode):
        self.mode = mode

    def fit(self, df):
        d = features(df, self.mode)
        self.cats = list(d.select_dtypes(exclude='number').columns)
        self.levels = {c: sorted(d[c].unique()) for c in self.cats}
        self.ranks = {}
        if self.mode.endswith('rank'):
            for c in RANKS:
                self.ranks[c] = {k: np.sort(g[c].dropna().to_numpy()) for k, g in d.groupby('cohort')}
                self.ranks[c]['<global>'] = np.sort(d[c].dropna().to_numpy())
        return self

    def transform(self, df, kind):
        d = features(df, self.mode)
        for c, refs in self.ranks.items():
            result = np.full(len(d), np.nan)
            for cohort, positions in d.groupby('cohort').indices.items():
                ref = refs.get(cohort, refs['<global>'])
                values = d[c].iloc[positions].to_numpy()
                if len(ref):
                    result[positions] = (np.searchsorted(ref, values, 'left') +
                                         np.searchsorted(ref, values, 'right')) / (2 * len(ref))
                result[np.asarray(positions)[pd.isna(values)]] = np.nan
            d[c + '_cohort_pct'] = result
        for c in self.cats:
            if kind.startswith('lgb'):
                d[c] = pd.Categorical(d[c], categories=self.levels[c])
            else:
                d[c] = d[c].astype(str)
        if kind == 'mlp':
            log_cols = [c for c in d.select_dtypes('number')
                        if any(s in c for s in ['interactions','interaction_volume','active_days',
                                               'unique_sites','studied_credits','registration_days'])
                        and not c.endswith('_cohort_pct')]
            for c in log_cols:
                d[c] = np.sign(d[c]) * np.log1p(d[c].abs())
        return d


def splits(df, seed, n=5):
    d = normalize(df)
    groups = pd.util.hash_pandas_object(d, index=False).to_numpy()
    strat = d.code_module + '_' + d.code_presentation + '_' + df.at_risk.astype(str)
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    out = list(splitter.split(d, strat, groups))
    for a, b in out:
        assert not np.intersect1d(groups[a], groups[b]).size
    return out, groups


def new_model(kind, seed, cats, legacy=False):
    if kind == 'mlp':
        processing = ColumnTransformer([
            ('num', make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
                                   StandardScaler()), make_column_selector(dtype_include=np.number)),
            ('cat', OneHotEncoder(handle_unknown='ignore',sparse_output=False), cats)])
        return make_pipeline(processing, MLPClassifier(hidden_layer_sizes=(64,32), alpha=10.,
            learning_rate_init=.001,batch_size=256,max_iter=100,early_stopping=True,
            validation_fraction=.15,n_iter_no_change=8,random_state=seed))
    if kind.startswith('lgb'):
        return lgb.LGBMClassifier(n_estimators=600, learning_rate=.03,
            num_leaves=15, min_child_samples=40, colsample_bytree=.8,
            reg_lambda=5., verbosity=-1, n_jobs=8, random_state=seed)
    return CatBoostClassifier(iterations=345 if legacy else 500, depth=6,
        learning_rate=.05, l2_leaf_reg=3., loss_function='Logloss',
        random_seed=seed, cat_features=cats, thread_count=8,
        verbose=False, allow_writing_files=False)


def threshold(y, p):
    ts = np.linspace(.25, .55, 61)
    scores = np.array([f1_score(y, p >= t) for t in ts])
    # Smooth a narrow +/-0.01 neighbourhood to avoid choosing one isolated peak.
    smooth = np.convolve(np.pad(scores, (2, 2), mode='edge'), np.ones(5)/5, mode='valid')
    return float(ts[np.argmax(smooth)])


def metrics(y, p, label):
    return dict(f1=float(f1_score(y, label, zero_division=0)),
        precision=float(precision_score(y, label, zero_division=0)),
        recall=float(recall_score(y, label, zero_division=0)),
        auc=float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
        n=int(len(y)), positive_rate=float(np.mean(label)))


def fit_predict(train, valid, test, kind, mode, seed, legacy=False):
    prep = FoldFeatures(mode).fit(train)
    x = prep.transform(train, kind)
    m = new_model(kind, seed, prep.cats, legacy)
    m.fit(x, train.at_risk.to_numpy())
    pv = m.predict_proba(prep.transform(valid, kind))[:, 1]
    pt = m.predict_proba(prep.transform(test, kind))[:, 1] if test is not None else None
    if kind == 'lgb_expert':
        # Shrink a specialist toward the global model rather than hard replacement.
        def hard(frame):
            return np.isclose(frame.interaction_volume, frame[WEEKS].sum(axis=1)) & frame.no_submission_by_cutoff.eq(0)
        mask = hard(train)
        expert = new_model('lgb', seed, prep.cats)
        expert.fit(x.loc[mask], train.loc[mask, 'at_risk'].to_numpy())
        vm = hard(valid).to_numpy()
        pv[vm] = .5 * pv[vm] + .5 * expert.predict_proba(prep.transform(valid, kind).loc[vm])[:, 1]
        if test is not None:
            tm = hard(test).to_numpy()
            pt[tm] = .5 * pt[tm] + .5 * expert.predict_proba(prep.transform(test, kind).loc[tm])[:, 1]
    return pv, pt


def run_nested(train, test, kind, mode, seed, out, legacy=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    y = train.at_risk.to_numpy()
    outer, groups = splits(train, seed)
    oof = np.full(len(train), np.nan)
    labels = np.zeros(len(train), int)
    fold_ids = np.full(len(train), -1)
    tests, thresholds, logs = [], [], []
    inner_archive = []
    for k, (a, b) in enumerate(outer):
        tick = time.monotonic()
        fit = train.iloc[a].reset_index(drop=True)
        inner, _ = splits(fit, seed + 1000 + k, 3)
        ip = np.full(len(a), np.nan)
        inner_ids = np.full(len(a), -1)
        for j, (ia, ib) in enumerate(inner):
            ip[ib], _ = fit_predict(fit.iloc[ia], fit.iloc[ib], None, kind, mode, seed + j, legacy)
            inner_ids[ib] = j
        assert np.isfinite(ip).all() and (inner_ids >= 0).all()
        t = threshold(y[a], ip)
        pv, pt = fit_predict(train.iloc[a], train.iloc[b], test, kind, mode, seed, legacy)
        oof[b] = pv
        labels[b] = pv >= t
        fold_ids[b] = k
        tests.append(pt)
        thresholds.append(t)
        row = dict(fold=k, threshold=t, seconds=time.monotonic()-tick,
                   **metrics(y[b], pv, labels[b]))
        logs.append(row)
        inner_archive.append(pd.DataFrame(dict(row=a, outer_fold=k, inner_fold=inner_ids,
                                               y=y[a], probability=ip)))
        print(json.dumps(row), flush=True)
    assert np.isfinite(oof).all() and (fold_ids >= 0).all()
    d = features(train, 'clean')
    masks = dict(all=np.ones(len(y), bool), active=d.no_activity.eq(0).to_numpy(),
        hard=(d.no_activity.eq(0) & train.no_submission_by_cutoff.eq(0)).to_numpy(),
        m07=d.code_module.eq('m07').to_numpy(), no_activity=d.no_activity.eq(1).to_numpy())
    result = dict(kind=kind, mode=mode, seed=seed, legacy=legacy,
        model_params=(dict(hidden_layer_sizes=[64,32],alpha=10.,learning_rate_init=.001,
                           batch_size=256,max_iter=100,early_stopping=True,validation_fraction=.15,
                           n_iter_no_change=8,random_state=seed) if kind == 'mlp' else
                      new_model(kind, seed, list(features(train, mode).select_dtypes(exclude='number').columns), legacy).get_params()),
        specialist_weight=.5 if kind == 'lgb_expert' else None,
        seconds=time.monotonic()-started, folds=logs,
        segments={name:metrics(y[ix], oof[ix], labels[ix]) for name, ix in masks.items()},
        calibration_threshold=threshold(y, oof),
        versions={p:version(p) for p in ['numpy','pandas','scikit-learn','catboost','lightgbm']},
        input_sha256={p:hashlib.sha256(Path('data',p).read_bytes()).hexdigest()
                      for p in ['train.csv','test.csv','sample_submission.csv']})
    pd.DataFrame(dict(id=train.id, y=y, fold=fold_ids, group=groups,
                      probability=oof, prediction=labels)).to_csv(out/'oof.csv', index=False)
    pd.concat(inner_archive).to_csv(out/'inner_oof.csv', index=False)
    pd.DataFrame(dict(id=test.id, probability=np.mean(tests, axis=0))).to_csv(out/'test_probabilities.csv', index=False)
    np.savez_compressed(out/'test_fold_probabilities.npz', probabilities=tests, thresholds=thresholds)
    (out/'summary.json').write_text(json.dumps(result, indent=2))
    (out/'train_only_snapshot.py').write_text(Path(__file__).read_text())
    print(json.dumps(result['segments']), flush=True)
    return result
