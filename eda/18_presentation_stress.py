"""Held-out presentation stress test: train-only inner threshold, no test labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import time
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.train_only import fit_predict, splits, threshold, metrics


def run(kind,mode,seed=20261031):
    tr=pd.read_csv('data/train.csv');y=tr.at_risk.to_numpy()
    out=Path('outputs/eda/18_presentation_stress')/f'{kind}_{mode}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise ValueError('Already completed')
    started=time.monotonic();oof=np.full(len(tr),np.nan);labels=np.zeros(len(tr),int);rows=[]
    for pres in sorted(tr.code_presentation.unique()):
        a=np.flatnonzero(tr.code_presentation.ne(pres));b=np.flatnonzero(tr.code_presentation.eq(pres))
        train=tr.iloc[a].reset_index(drop=True)
        ss,_=splits(train,seed,3);ip=np.zeros(len(a))
        for k,(ia,ib) in enumerate(ss):
            ip[ib],_=fit_predict(train.iloc[ia],train.iloc[ib],None,kind,mode,seed+k)
        t=threshold(y[a],ip)
        oof[b],_=fit_predict(tr.iloc[a],tr.iloc[b],None,kind,mode,seed)
        labels[b]=oof[b]>=t
        rows.append(dict(presentation=pres,threshold=t,**metrics(y[b],oof[b],labels[b])))
        print(rows[-1],flush=True)
    result=dict(kind=kind,mode=mode,seed=seed,seconds=time.monotonic()-started,
                per_presentation=rows,overall=metrics(y,oof,labels))
    pd.DataFrame(dict(id=tr.id,y=y,probability=oof,prediction=labels,
                      presentation=tr.code_presentation)).to_csv(out/'oof.csv',index=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4));table=pd.DataFrame(rows).set_index('presentation')
    table.f1.plot.bar(ax=axes[0]);table.auc.plot.bar(ax=axes[1]);axes[0].set_title('F1: unseen presentation');axes[1].set_title('AUC: unseen presentation')
    fig.tight_layout();fig.savefig(out/'stress.png',dpi=130);plt.close(fig)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',required=True);p.add_argument('--mode',required=True)
    args=p.parse_args();run(args.kind,args.mode)
