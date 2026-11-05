"""Questions: placeholder exceptions, cutoff, motifs, difficult segments, fold hygiene."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.train_only import normalize, features, FoldFeatures, splits, WEEKS, ACT


def run(data_dir=Path('data'), out=Path('outputs/eda/13_question_audit')):
    out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(data_dir/'train.csv')
    te = pd.read_csv(data_dir/'test.csv')
    d = features(tr, 'motif')
    lines = []
    def report(title, value):
        lines.append('\n'+title+'\n'+str(value))
    report('SHAPE', {'train':tr.shape, 'test':te.shape})
    report('HIDDEN TOKENS', tr.astype(str).isin(['-','?']).sum().loc[lambda x:x.gt(0)])
    report('COURSE RISK', tr.groupby('code_module').at_risk.agg(['size','mean']))
    report('PLACEHOLDER BLOCK', d.groupby('no_activity').at_risk.agg(['size','mean'])
           if 'at_risk' in d else tr.assign(no_activity=d.no_activity).groupby('no_activity').at_risk.agg(['size','mean']))
    report('UNIQUE ACTIVITY VECTORS AMONG FORMULA VIOLATORS', tr.loc[d.no_activity.eq(1), ACT].drop_duplicates())
    anomalies = tr[tr.has_score.eq(0) & (tr.avg_submission_delay.ne(-1) | tr.weighted_score_total.ne(4.25))]
    anomalies.to_csv(out/'no_score_submission_exceptions.csv', index=False)
    report('NO SCORE WITH NONPLACEHOLDER SUBMISSION INFO', anomalies[['id','code_module','submitted_count',
           'late_submission_count','avg_submission_delay','weighted_score_total','at_risk']])
    missing = d.no_activity.eq(1)
    active = ~missing
    formulas = pd.Series({
        'volume_minus_week_sum':float(np.max(np.abs(tr.loc[active,'interaction_volume']-tr.loc[active,WEEKS].sum(axis=1)))),
        'early_minus_w1_w2':float(np.max(np.abs(tr.loc[active,'early_interactions']-tr.loc[active,WEEKS[:2]].sum(axis=1)))),
        'late_minus_w3_w4':float(np.max(np.abs(tr.loc[active,'late_interactions']-tr.loc[active,WEEKS[2:]].sum(axis=1)))),
        'max_first_day':int(tr.loc[active,'first_activity_day'].max()),
        'max_last_day':int(tr.loc[active,'last_activity_day'].max()),
        'rows_last_day_28':int(tr.loc[active,'last_activity_day'].eq(28).sum()),
        'rows_first_day_28':int(tr.loc[active,'first_activity_day'].eq(28).sum()),
        'activity_days_gt_span_plus_1':int((d.active_days>d.activity_span_days+1).sum()),
    })
    formulas.to_csv(out/'formulas.csv')
    report('FORMULAS AND CUTOFF', formulas)
    for name, mask in [('all',np.ones(len(tr),bool)), ('hard',active & tr.no_submission_by_cutoff.eq(0)),
                       ('m07', d.code_module.eq('m07'))]:
        t = tr.loc[mask].assign(motif=d.loc[mask,'activity_motif']).groupby('motif').at_risk.agg(['size','mean'])
        t.to_csv(out/f'motif_{name}.csv')
        report('MOTIF '+name, t)
    n = normalize(tr)
    group = pd.util.hash_pandas_object(n,index=False)
    g = tr.assign(group=group).groupby('group').at_risk.agg(['size','nunique'])
    report('EXACT DUPLICATE GROUPS', g[g['size'].gt(1)])
    outer, _ = splits(tr,42)
    clean_groups=pd.util.hash_pandas_object(features(tr,'clean'),index=False).to_numpy()
    cross=[len(np.intersect1d(clean_groups[a],clean_groups[b])) for a,b in outer]
    report('CLEANED FEATURE DUPLICATES CROSSING EACH FOLD', cross)
    assert cross==[0]*5
    a,b=outer[0]
    prep=FoldFeatures('motif_rank').fit(tr.iloc[a])
    x=prep.transform(tr.iloc[b],'cat')
    # Validation transformation is invariant to validation batch composition.
    single=prep.transform(tr.iloc[b[:1]],'cat')
    assert np.allclose(x.filter(like='_cohort_pct').iloc[:1],single.filter(like='_cohort_pct'), equal_nan=True)
    assert not np.isinf(x.select_dtypes('number').to_numpy()).any()
    report('FOLD LOCAL RANK CHECK', 'PASS: transforming first validation row alone produces the same ranks')
    rows=[]
    for c in ['interaction_volume','avg_score','avg_submission_delay','weighted_score_total','active_days']:
        rows.append(dict(feature=c,raw_missing=tr[c].isna().sum(),clean_missing=d[c].isna().sum(),
                         raw_median=tr[c].median(),clean_median=d[c].median()))
    pd.DataFrame(rows).to_csv(out/'before_after.csv',index=False)
    example_idx=list(tr.index[missing][:2])+list(anomalies.index[:3])+list(tr.index[tr.has_score.eq(1)&tr.avg_score.eq(77)][:2])
    tr.loc[example_idx].to_csv(out/'examples_before.csv',index=False)
    d.loc[example_idx].to_csv(out/'examples_after.csv',index=False)
    sig=pd.concat([tr.assign(split='train'),te.assign(split='test')]).groupby(
        ['split','code_module','code_presentation']).agg(n=('id','size'),
        lengths=('module_presentation_length', lambda s:','.join(map(str, sorted(s.unique())))),
        has_score=('has_score','mean'))
    sig.to_csv(out/'course_signatures.csv')
    report('GGG/M07 FEATURE ONLY EVIDENCE',sig.loc[(slice(None),['GGG','M07'],slice(None)),:])
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for label,color in [(0,'#3b6d98'),(1,'#c35c43')]:
        mask=active & tr.at_risk.eq(label)
        axes[0,0].plot(range(1,5), np.log1p(tr.loc[mask,WEEKS]).mean(),marker='o',label=f'y={label}',color=color)
    axes[0,0].set(title='Observed weekly totals: mean log1p',xticks=[1,2,3,4],xlabel='Week');axes[0,0].legend()
    hard=active & tr.no_submission_by_cutoff.eq(0)
    tab=tr.loc[hard].assign(motif=d.loc[hard,'activity_motif']).groupby('motif').at_risk.agg(['size','mean'])
    tab['mean'].plot.bar(ax=axes[0,1],color='#3b6d98');axes[0,1].set(title='Risk by observed motif: active, nothing missed',ylim=(0,1))
    for c,ax in zip(['active_days','avg_score'],axes[1]):
        ax.hist(tr[c],bins=35,alpha=.5,label='raw');ax.hist(d[c].dropna(),bins=35,alpha=.5,label='clean')
        ax.set(title=f'{c}: before/after',yscale='log');ax.legend()
    fig.tight_layout();fig.savefig(out/'audit.png',dpi=130);plt.close(fig)
    (out/'report.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))
    return pd.DataFrame(rows)


if __name__=='__main__':
    run()
