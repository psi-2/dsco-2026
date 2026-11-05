"""Freeze a train-selected method, its CSV and reproducibility manifest. No uploads."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import hashlib
from importlib.metadata import version
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from src.train_only import threshold, metrics, fit_predict


def candidate_path(name,seed):
    if name.endswith('_legacy'):
        return Path('outputs/experiments')/f'{name[:-7]}_{seed}_legacy'
    return Path('outputs/experiments')/f'{name}_{seed}'


def freeze(name,seeds,out=Path('outputs/final')):
    paths=[candidate_path(name,s) for s in seeds]
    summaries=[json.loads((p/'summary.json').read_text()) for p in paths]
    representative=summaries[0]
    if representative.get('legacy'):raise ValueError('Historical configuration is comparison-only')
    components=[]
    if 'bases' in representative:
        for base in representative['bases']:
            b=json.loads((candidate_path(base,seeds[0])/'summary.json').read_text())
            components.append([b['kind'],b['mode'],b.get('legacy',False)])
    else:
        components=[[representative['kind'],representative['mode'],False]]
    chosen=[pd.read_csv(p/'oof.csv') for p in paths]
    tests=[pd.read_csv(p/'test_probabilities.csv') for p in paths]
    tr=pd.read_csv('data/train.csv');te=pd.read_csv('data/test.csv');sample=pd.read_csv('data/sample_submission.csv')
    for a in chosen:assert a.id.equals(tr.id) and np.array_equal(a.y,tr.at_risk)
    for a in tests:assert a.id.equals(te.id)
    assert seeds[0]==42 and len(components)==1
    p_oof=chosen[0].probability.to_numpy()
    kind,mode,legacy=components[0]
    p_test,_=fit_predict(tr,te,None,kind,mode,42,legacy)
    assert np.isfinite(p_test).all() and ((p_test>=0)&(p_test<=1)).all()
    t=threshold(tr.at_risk.to_numpy(),p_oof)
    submission=sample[['id']].merge(pd.DataFrame(dict(id=te.id,at_risk=(p_test>=t).astype(int))),
                                  on='id',how='left',validate='one_to_one',sort=False)
    assert len(submission)==6502 and submission.id.equals(sample.id)
    assert submission.notna().all().all() and set(submission.at_risk.unique())<={0,1}
    csv=submission.to_csv(index=False,lineterminator='\n')
    sha=hashlib.sha256(csv.encode()).hexdigest()
    deltas=[]
    for s,d in zip(seeds,summaries):
        b=json.loads((candidate_path('cat_raw_legacy',s)/'summary.json').read_text())
        deltas.append(dict(seed=s,delta_f1=d['segments']['all']['f1']-b['segments']['all']['f1'],
            delta_hard=d['segments']['hard']['f1']-b['segments']['hard']['f1'],
            delta_m07=d['segments']['m07']['f1']-b['segments']['m07']['f1']))
    initial=[z for z in deltas if z['seed'] in [42,137]]
    confirmed=[z for z in deltas if z['seed']==20261031]
    eligible=(len(initial)==2 and len(confirmed)==1 and np.mean([z['delta_f1'] for z in initial])>=.001
        and all(z['delta_f1']>0 and z['delta_hard']>=-.005 and z['delta_m07']>=-.005 for z in deltas))
    selection=dict(name=name,components=components,seeds=seeds,
        derived_name=representative.get('name'),strength=representative.get('strength'),
        route=representative.get('route'),
        inference='full_train_single',inference_model_seed=42,calibration_cv_seed=42,
        expected_sha256=sha,selection_source='train nested CV only; no public-score selection')
    selection['ablation_components']=[['cat','raw',False],['cat','clean',False],['lgb','raw',False]]
    manifest=dict(created_wib=datetime.now(ZoneInfo('Asia/Jakarta')).isoformat(),selection=selection,
        eligible_for_submission=bool(eligible),promotion_deltas=deltas,
        threshold=t,calibration_metrics_not_independent=metrics(tr.at_risk,p_oof,p_oof>=t),
        nested_f1_per_seed=[d['segments']['all']['f1'] for d in summaries],
        nested_f1_mean=float(np.mean([d['segments']['all']['f1'] for d in summaries])),
        nested_f1_seed_std=float(np.std([d['segments']['all']['f1'] for d in summaries])),
        submission_sha256=sha,input_sha256={p:hashlib.sha256(Path('data',p).read_bytes()).hexdigest()
                                          for p in ['train.csv','test.csv','sample_submission.csv']},
        source_runs=[str(p) for p in paths],
        versions={p:version(p) for p in ['numpy','pandas','scikit-learn','catboost','lightgbm','scipy','matplotlib']})
    out.mkdir(parents=True,exist_ok=True)
    (out/'submission.csv').write_text(csv)
    (out/'selection.json').write_text(json.dumps(selection,indent=2))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    pd.DataFrame(dict(id=tr.id,y=tr.at_risk,probability=p_oof)).to_csv(out/'oof_probabilities.csv',index=False)
    pd.DataFrame(dict(id=te.id,probability=p_test)).to_csv(out/'test_probabilities.csv',index=False)
    print(json.dumps(manifest,indent=2))
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',required=True)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,137,20261031])
    args=parser.parse_args();freeze(args.name,args.seeds)
