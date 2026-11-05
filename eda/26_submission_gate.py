"""Read-only pre-upload gate: real quota, actual deadline, completed notebook and unique CSV."""
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import time
import json
import hashlib
import pandas as pd

root=Path('outputs/submissions');root.mkdir(exist_ok=True)
now=datetime.now(ZoneInfo('Asia/Jakarta'))
assert now.date().isoformat()=='2026-10-31','Submission authorized only today WIB'
paths={k:root/f'pre_{k}.json' for k in ['limits','metadata']}
paths['history']=root/'pre_history.csv'
for p in paths.values():assert 0<=time.time()-p.stat().st_mtime<180,'Refresh Kaggle evidence before upload'
limits=json.loads(paths['limits'].read_text())
history=pd.read_csv(paths['history'])
metadata=json.loads(paths['metadata'].read_text())
competition=next(d for d in metadata if d['ref'].endswith('/data-science-club-olympiads-competition'))
deadline=datetime.fromisoformat(competition['deadline']).replace(tzinfo=timezone.utc)
assert now.astimezone(timezone.utc)<deadline,'Competition deadline passed'
assert limits.get('numAllowedNow',0)>0,'No actual Kaggle allowance'
dates=pd.to_datetime(history.date,utc=True,format='mixed').dt.tz_convert('Asia/Jakarta')
today=int(dates.dt.date.eq(now.date()).sum())
assert today<3 and limits.get('numToday',0)<3,'Daily cap exhausted'
manifest=json.loads(Path('outputs/final/manifest.json').read_text())
assert manifest['eligible_for_submission'],'CV promotion gate did not pass'
audit=json.loads(Path('outputs/audit/artifact_audit.json').read_text())
assert audit.get('final',{}).get('status')=='PASS','Notebook/reproducibility audit unfinished'
csv=Path('outputs/final/submission.csv');sha=hashlib.sha256(csv.read_bytes()).hexdigest()
assert sha==manifest['submission_sha256']
assert not history.description.astype('string').fillna('').str.contains(sha[:16],regex=False).any(),'Hash already present in server submission history'
assert sha==audit['final']['hashes'][str(csv)]
ledger_path=root/'ledger.json'
ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
assert len(ledger)<3 and sha not in [r['submission_sha256'] for r in ledger],'Repeated CSV or session cap'
report=dict(time_wib=now.isoformat(),deadline_wib=deadline.astimezone(ZoneInfo('Asia/Jakarta')).isoformat(),
    actual_allowance=limits['numAllowedNow'],submissions_today_wib=today,
    submission_sha256=sha,eligible=True,filename=str(csv),
    known_duplicate_coverage='local historical CSVs and session ledger; no old predictions used for modelling')
(root/'gate.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
