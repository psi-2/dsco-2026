"""Read completed experiments, paired uncertainty, segment errors, promotion gates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.train_only import features, metrics


def paired_ci(base, candidate, draws=800):
    assert base[['id','y','fold','group']].equals(candidate[['id','y','fold','group']])
    y=base.y.to_numpy();a=base.prediction.to_numpy();b=candidate.prediction.to_numpy()
    _,groups=np.unique(base.group.to_numpy(),return_inverse=True)
    n=groups.max()+1
    counts=np.array([np.bincount(groups,weights=z,minlength=n) for z in
        [(y==1)&(a==1),(y==0)&(a==1),(y==1)&(a==0),
         (y==1)&(b==1),(y==0)&(b==1),(y==1)&(b==0)]])
    rng=np.random.default_rng(91031);delta=[]
    for _ in range(draws):
        c=counts[:,rng.integers(0,n,n)].sum(axis=1)
        delta.append(2*c[3]/(2*c[3]+c[4]+c[5])-2*c[0]/(2*c[0]+c[1]+c[2]))
    return np.quantile(delta,[.025,.975]).tolist()


def run(root=Path('outputs/experiments'), out=Path('outputs/eda/17_compare_results')):
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for p in sorted(root.glob('*/summary.json')):
        d=json.loads(p.read_text());r=dict(name=p.parent.name,seed=d['seed'],seconds=d['seconds'])
        for seg,stats in d['segments'].items():
            for metric,value in stats.items():r[f'{seg}_{metric}']=value
        r['fold_f1_std']=float(np.std([z['f1'] for z in d['folds']]))
        r['threshold_std']=float(np.std([z['threshold'] for z in d['folds']]))
        records.append(r)
    table=pd.DataFrame(records)
    table.to_csv(out/'metrics.csv',index=False)
    print(table[['name','all_f1','all_precision','all_recall','all_auc','hard_f1','m07_f1','seconds']].to_string(index=False))
    promotions=[]
    for r in records:
        baseline=root/f"cat_raw_{r['seed']}_legacy"
        if not baseline.exists() or r['name']==baseline.name:continue
        b=json.loads((baseline/'summary.json').read_text())
        a=pd.read_csv(baseline/'oof.csv');c=pd.read_csv(root/r['name']/'oof.csv')
        ci=paired_ci(a,c)
        promotions.append(dict(name=r['name'],seed=r['seed'],
            delta_f1=r['all_f1']-b['segments']['all']['f1'],ci_low=ci[0],ci_high=ci[1],
            delta_hard=r['hard_f1']-b['segments']['hard']['f1'],
            delta_m07=r['m07_f1']-b['segments']['m07']['f1']))
    pd.DataFrame(promotions).to_csv(out/'paired_vs_baseline.csv',index=False)
    component_pairs=[('lgb_raw','lgb_clean'),('lgb_clean','lgb_clean_rank'),
        ('lgb_clean_rank','lgb_motif_rank'),('lgb_motif_rank','lgb_expert_motif_rank'),
        ('cat_raw','cat_clean'),('cat_clean','cat_clean_rank'),
        ('cat_clean_rank','cat_motif_rank'),('cat_clean_rank','blend_rank'),
        ('blend_rank','pooled_rank_c01'),('blend_rank','pooled_rank_c1'),
        ('cat_clean_rank','route_m07'),('cat_clean','route_m07')]
    ablations=[]
    for seed in [42,137]:
        for base,candidate in component_pairs:
            a=root/f'{base}_{seed}';b=root/f'{candidate}_{seed}'
            if not all((p/'summary.json').exists() for p in [a,b]):continue
            da=json.loads((a/'summary.json').read_text());db=json.loads((b/'summary.json').read_text())
            ci=paired_ci(pd.read_csv(a/'oof.csv'),pd.read_csv(b/'oof.csv'))
            ablations.append(dict(base=base,candidate=candidate,seed=seed,
                delta_f1=db['segments']['all']['f1']-da['segments']['all']['f1'],
                ci_low=ci[0],ci_high=ci[1],
                delta_hard=db['segments']['hard']['f1']-da['segments']['hard']['f1'],
                delta_m07=db['segments']['m07']['f1']-da['segments']['m07']['f1']))
    pd.DataFrame(ablations).to_csv(out/'paired_component_ablations.csv',index=False)
    if promotions:
        print('\nPaired vs baseline (selection uncertainty remains)\n',pd.DataFrame(promotions).to_string(index=False))
    tr=pd.read_csv('data/train.csv');d=features(tr,'motif')
    concentrations=[]
    for r in records:
        o=pd.read_csv(root/r['name']/'oof.csv')
        errors=d[['code_module','code_presentation','activity_motif','no_activity']].copy()
        errors['y']=o.y;errors['probability']=o.probability;errors['prediction']=o.prediction
        errors['fp']=o.y.eq(0)&o.prediction.eq(1);errors['fn']=o.y.eq(1)&o.prediction.eq(0)
        err=o.prediction.ne(o.y)
        hard=d.no_activity.eq(0)&tr.no_submission_by_cutoff.eq(0)
        concentrations.append(dict(name=r['name'],errors=int(err.sum()),
            hard_errors=int((err&hard).sum()),hard_error_share=float((err&hard).sum()/err.sum()),
            fully_active_motif_errors=int((err&d.activity_motif.eq('15')).sum())))
        for seg in ['code_module','activity_motif']:
            rows=[]
            for name,g in errors.groupby(seg):
                rows.append(dict(segment=name,fp=int(g.fp.sum()),fn=int(g.fn.sum()),
                                 **metrics(g.y,g.probability,g.prediction)))
            pd.DataFrame(rows).to_csv(out/f"errors_{r['name']}_{seg}.csv",index=False)
    pd.DataFrame(concentrations).to_csv(out/'error_concentration.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(17,6))
    for column,ax in zip(['all_f1','hard_f1','m07_f1'],axes):
        for seed,g in table.groupby('seed'):
            ax.scatter(g[column],g.name,s=28,label=f'seed {seed}')
        ax.set_xlabel(column);ax.grid(alpha=.25)
    axes[0].legend();fig.tight_layout();fig.savefig(out/'comparison.png',dpi=130);plt.close(fig)
    return table


if __name__=='__main__':run()
