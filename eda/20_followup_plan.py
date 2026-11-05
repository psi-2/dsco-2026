"""Follow-up hypotheses, sequential modelling only. Run after plan handle terminates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
from src.train_only import run_nested
import importlib.util


if __name__=='__main__':
    root=Path('outputs/experiments')
    tr=pd.read_csv('data/train.csv');te=pd.read_csv('data/test.csv')
    # Fixed budget 500 comparisons remove the legacy 345 vs 500 iteration confound.
    plan=[(kind,mode,seed) for kind,mode in [('lgb_expert','motif_rank'),('cat','raw'),('cat','clean')]
          for seed in [42,137]]
    plan.append(('mlp','motif_rank',42))
    for kind,mode,seed in plan:
        now=datetime.now(ZoneInfo('Asia/Jakarta'))
        if now.date().isoformat()!='2026-10-31':raise SystemExit('Authorized date ended')
        name=f'{kind}_{mode}_{seed}';out=root/name
        if (out/'summary.json').exists():continue
        out.mkdir(exist_ok=True)
        with (root/'execution.jsonl').open('a') as f:
            f.write(json.dumps(dict(name=name,event='start',time=now.isoformat(),reason='hard-segment hypothesis or fixed-budget ablation'))+'\n')
        print('START',name,flush=True)
        try:
            result=run_nested(tr,te,kind,mode,seed,out)
        except Exception as exc:
            with (root/'execution.jsonl').open('a') as f:
                f.write(json.dumps(dict(name=name,event='failure',error=repr(exc)))+'\n')
            raise
        with (root/'execution.jsonl').open('a') as f:
            f.write(json.dumps(dict(name=name,event='end',time=datetime.now(ZoneInfo('Asia/Jakarta')).isoformat(),exit_code=0))+'\n')
        print('END',name,result['segments']['all']['f1'],flush=True)
