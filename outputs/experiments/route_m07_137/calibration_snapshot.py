"""Nested blend and partial-pooling calibration ablations using inner predictions only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from src.train_only import threshold, metrics, features


class PooledCalibration:
    def __init__(self, strength=.1):
        self.strength = strength
    def fit(self, df, p, y):
        self.enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
        cats=self.enc.fit_transform(df[['code_module','cohort']])
        x=np.column_stack([logit(np.clip(p,1e-6,1-1e-6)),cats])
        self.model=LogisticRegression(C=self.strength,max_iter=1000).fit(x,y)
        return self
    def predict(self,df,p):
        cats=self.enc.transform(df[['code_module','cohort']])
        return self.model.predict_proba(np.column_stack([logit(np.clip(p,1e-6,1-1e-6)),cats]))[:,1]


def derive(seed, bases, name, strength=None, route=None):
    root=Path('outputs/experiments')
    out=root/f'{name}_{seed}'
    if (out/'summary.json').exists():
        print('SKIP completed',out);return
    started=time.monotonic()
    train=pd.read_csv('data/train.csv');test=pd.read_csv('data/test.csv')
    d=features(train,'clean');dt=features(test,'clean')
    y=train.at_risk.to_numpy()
    bs=[root/f'{base}_{seed}' for base in bases]
    oo=[pd.read_csv(b/'oof.csv') for b in bs]
    ins=[pd.read_csv(b/'inner_oof.csv') for b in bs]
    ts=[np.load(b/'test_fold_probabilities.npz')['probabilities'] for b in bs]
    for a in oo[1:]:assert oo[0][['id','fold','group']].equals(a[['id','fold','group']])
    for a in ins[1:]:assert ins[0][['row','outer_fold','inner_fold','y']].equals(a[['row','outer_fold','inner_fold','y']])
    ip=np.mean([a.probability.to_numpy() for a in ins],axis=0)
    op=np.mean([a.probability.to_numpy() for a in oo],axis=0)
    tp=np.mean(ts,axis=0)
    if route is not None:
        assert route=='m07_rank_free' and len(bases)==2
        im=d.code_module.iloc[ins[0].row].eq('m07').to_numpy()
        om=d.code_module.eq('m07').to_numpy();tm=dt.code_module.eq('m07').to_numpy()
        ip=np.where(im,ins[1].probability.to_numpy(),ins[0].probability.to_numpy())
        op=np.where(om,oo[1].probability.to_numpy(),oo[0].probability.to_numpy())
        tp=np.where(tm[None,:],ts[1],ts[0])
    pred=np.zeros(len(y),int);oof=np.zeros(len(y));test_folds=[];logs=[];inner=[];params=[]
    for k in range(5):
        inside=ins[0].outer_fold.eq(k).to_numpy();rows=ins[0].loc[inside,'row'].to_numpy()
        outside=oo[0].fold.eq(k).to_numpy()
        pi,po,pt=ip[inside],op[outside],tp[k]
        if strength is not None:
            cal=PooledCalibration(strength).fit(d.iloc[rows],pi,y[rows])
            pi=cal.predict(d.iloc[rows],pi)
            po=cal.predict(d.loc[outside],po)
            pt=cal.predict(dt,pt)
            params.append(dict(coef=cal.model.coef_.tolist(),intercept=cal.model.intercept_.tolist(),
                               categories=[c.tolist() for c in cal.enc.categories_]))
        t=threshold(y[rows],pi)
        oof[outside]=po;pred[outside]=po>=t;test_folds.append(pt)
        logs.append(dict(fold=k,threshold=t,**metrics(y[outside],po,pred[outside])))
        inner.append(ins[0].loc[inside,['row','outer_fold','inner_fold','y']].assign(probability=pi))
    masks=dict(all=np.ones(len(y),bool),active=d.no_activity.eq(0).to_numpy(),
        hard=(d.no_activity.eq(0)&train.no_submission_by_cutoff.eq(0)).to_numpy(),
        m07=d.code_module.eq('m07').to_numpy(),no_activity=d.no_activity.eq(1).to_numpy())
    result=dict(seed=seed,bases=bases,name=name,strength=strength,route=route,folds=logs,
        seconds=time.monotonic()-started,segments={n:metrics(y[ix],oof[ix],pred[ix]) for n,ix in masks.items()},
        calibration_threshold=threshold(y,oof),calibration_parameters=params)
    out.mkdir(exist_ok=True)
    oo[0].assign(probability=oof,prediction=pred).to_csv(out/'oof.csv',index=False)
    pd.concat(inner).to_csv(out/'inner_oof.csv',index=False)
    pd.DataFrame(dict(id=test.id,probability=np.mean(test_folds,axis=0))).to_csv(out/'test_probabilities.csv',index=False)
    np.savez_compressed(out/'test_fold_probabilities.npz',probabilities=test_folds,thresholds=[r['threshold'] for r in logs])
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    (out/'calibration_snapshot.py').write_text(Path(__file__).read_text())
    print(out.name,json.dumps(result['segments']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);args=p.parse_args()
    bases=['lgb_clean_rank','cat_clean_rank']
    derive(args.seed,bases,'blend_rank')
    derive(args.seed,bases,'pooled_rank_c01',.1)
    derive(args.seed,bases,'pooled_rank_c1',1.)
