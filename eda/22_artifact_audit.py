"""Integration audit of actual folds, thresholds, probabilities, notebook and CSV."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import hashlib
import numpy as np
import pandas as pd
from src.train_only import threshold, features, metrics, normalize


def run(require_final=True):
    tr=pd.read_csv('data/train.csv');te=pd.read_csv('data/test.csv');sample=pd.read_csv('data/sample_submission.csv')
    records=[]
    expected_groups=pd.util.hash_pandas_object(normalize(tr),index=False).to_numpy()
    clean=features(tr,'clean')
    masks=dict(all=np.ones(len(tr),bool),active=clean.no_activity.eq(0).to_numpy(),
        hard=(clean.no_activity.eq(0)&tr.no_submission_by_cutoff.eq(0)).to_numpy(),
        m07=clean.code_module.eq('m07').to_numpy(),no_activity=clean.no_activity.eq(1).to_numpy())
    for p in sorted(Path('outputs/experiments').glob('*/summary.json')):
        d=json.loads(p.read_text());folder=p.parent
        o=pd.read_csv(folder/'oof.csv',float_precision='round_trip');inner=pd.read_csv(folder/'inner_oof.csv',float_precision='round_trip')
        test=pd.read_csv(folder/'test_probabilities.csv',float_precision='round_trip')
        assert o.id.equals(tr.id) and test.id.equals(te.id)
        assert np.array_equal(o.group,expected_groups)
        assert np.array_equal(o.y,tr.at_risk) and o.fold.isin(range(5)).all()
        for probability in [o.probability,inner.probability,test.probability]:
            assert np.isfinite(probability).all() and probability.between(0,1).all()
        archived=np.load(folder/'test_fold_probabilities.npz')
        assert archived['probabilities'].shape==(5,6502)
        assert np.isfinite(archived['probabilities']).all()
        assert np.allclose(archived['probabilities'].mean(axis=0),test.probability,atol=1e-14,rtol=0)
        assert np.array_equal(archived['thresholds'],[r['threshold'] for r in d['folds']])
        for seg,mask in masks.items():
            computed=metrics(o.y[mask],o.probability[mask],o.prediction[mask])
            for key,value in computed.items():
                assert value is None and d['segments'][seg][key] is None or abs(value-d['segments'][seg][key])<1e-12
        for row in d['folds']:
            k=row['fold'];a=np.flatnonzero(o.fold.ne(k));b=np.flatnonzero(o.fold.eq(k))
            assert not np.intersect1d(o.group.iloc[a],o.group.iloc[b]).size
            inside=inner[inner.outer_fold.eq(k)]
            assert np.array_equal(np.sort(inside.row),a)
            assert np.array_equal(inside.y.to_numpy(),tr.at_risk.iloc[inside.row].to_numpy())
            assert threshold(inside.y.to_numpy(),inside.probability.to_numpy())==row['threshold']
            for j in range(3):
                ia=inside.loc[inside.inner_fold.ne(j),'row'];ib=inside.loc[inside.inner_fold.eq(j),'row']
                assert not np.intersect1d(o.group.iloc[ia],o.group.iloc[ib]).size
        records.append(dict(name=folder.name,status='PASS',folds=5,inner_rows=len(inner)))
    report=dict(completed_runs=records)
    if require_final:
        manifest=json.loads(Path('outputs/final/manifest.json').read_text())
        csv=Path('outputs/final/submission.csv');submission=pd.read_csv(csv)
        assert submission.shape==(6502,2) and list(submission)==['id','at_risk']
        assert submission.id.equals(sample.id) and submission.id.is_unique
        assert submission.notna().all().all() and set(submission.at_risk)<={0,1}
        assert hashlib.sha256(csv.read_bytes()).hexdigest()==manifest['submission_sha256']
        fp=pd.read_csv('outputs/final/test_probabilities.csv')
        assert fp.id.equals(te.id) and np.isfinite(fp.probability).all() and fp.probability.between(0,1).all()
        assert np.array_equal((fp.probability>=manifest['threshold']).astype(int),submission.at_risk)
        notebook=Path('notebooks/final_train_only.ipynb');nb=json.loads(notebook.read_text())
        codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        assert all(c.get('execution_count') is not None for c in nb['cells'] if c['cell_type']=='code')
        assert not [o for c in nb['cells'] for o in c.get('outputs',[]) if o.get('output_type')=='error']
        allcode='\n'.join(codes)
        assert 'COURSE_THRESHOLDS' not in allcode and 'from src' not in allcode and 'SKIP completed' not in allcode
        assert Path('outputs/final_notebook/submission.csv').read_bytes()==csv.read_bytes()
        previous=json.loads(Path('outputs/audit/historical_artifacts.json').read_text())
        assert manifest['submission_sha256'] not in [r['sha256'] for r in previous['historical_csv']]
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [notebook,Path('notebooks/build_final_train_only.py'),Path('src/train_only.py'),csv]}
        report['final']=dict(status='PASS',submission_rows=6502,hashes=hashes,
                             executed_code_cells=len(codes))
    Path('outputs/audit/artifact_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':run('--partial' not in sys.argv)
