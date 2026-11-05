"""Archive historical artifact provenance and conditional metrics without reusing them."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,f1_score

out=Path('outputs/audit');out.mkdir(exist_ok=True)
train=pd.read_csv('data/train.csv');sample=pd.read_csv('data/sample_submission.csv')
records=[]
for p in [Path('outputs/submission.csv'),Path('results/v1/submission.csv')]:
    d=pd.read_csv(p)
    records.append(dict(path=str(p),rows=len(d),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        sample_order_matches=d.id.equals(sample.id),binary_labels=bool(d.at_risk.isin([0,1]).all()),
        provenance='historical; not input to new training or selection'))
oof_path=Path('outputs/eda/09_model_compare/oof.npy')
old=np.load(oof_path,allow_pickle=True).item();metrics=[]
for name,p in old.items():
    p=np.asarray(p)
    assert p.shape==(len(train),) and np.isfinite(p).all()
    ts=np.linspace(.2,.8,241);scores=[f1_score(train.at_risk,p>t) for t in ts]
    metrics.append(dict(name=name,auc=roc_auc_score(train.at_risk,p),
        f1_calibration=max(scores),threshold=ts[np.argmax(scores)],
        warning='Conditional on source row order; old npy lacks row IDs, folds, seeds and input hash. Not nested evaluation.'))
pd.DataFrame(metrics).to_csv(out/'historical_oof_conditional_metrics.csv',index=False)
notebooks=[]
for p in Path('notebooks').glob('*.ipynb'):
    if p.name=='final_train_only.ipynb':continue
    nb=json.loads(p.read_text())
    notebooks.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        cells=len(nb['cells']),quarantined_gt_thresholds='course_gt' in p.name))
report=dict(historical_csv=records,notebooks=notebooks,
    historical_oof_sha256=hashlib.sha256(oof_path.read_bytes()).hexdigest())
(out/'historical_artifacts.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2));print(pd.DataFrame(metrics).to_string(index=False))
