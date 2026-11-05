"""Sequential local execution, durable log, no submission side effects."""
from pathlib import Path
import subprocess
import sys
import json
from datetime import datetime
from zoneinfo import ZoneInfo

PLAN = [('cat','raw',True), ('lgb','raw',False), ('lgb','clean',False),
        ('lgb','clean_rank',False), ('lgb','motif_rank',False),
        ('cat','clean_rank',False), ('cat','motif_rank',False),
        ('lgb_expert','motif_rank',False)]

if __name__=='__main__':
    seeds = [int(s) for s in sys.argv[1:]] or [42,137]
    root=Path('outputs/experiments')
    root.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        for kind,mode,legacy in PLAN:
            now = datetime.now(ZoneInfo('Asia/Jakarta'))
            if now.date().isoformat()!='2026-10-31':
                raise SystemExit('WIB date changed; no further experiments authorized.')
            name=f'{kind}_{mode}_{seed}'+('_legacy' if legacy else '')
            out=root/name
            if (out/'summary.json').exists():
                print('SKIP completed',name,flush=True)
                continue
            out.mkdir(exist_ok=True)
            command=[sys.executable,'eda/14_nested_experiment.py','--kind',kind,'--mode',mode,'--seed',str(seed)]
            if legacy: command.append('--legacy')
            with (root/'execution.jsonl').open('a') as f:
                f.write(json.dumps(dict(name=name,event='start',time=now.isoformat(),command=command))+'\n')
            print('START',name,flush=True)
            with (out/'run.log').open('a') as log:
                proc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            with (root/'execution.jsonl').open('a') as f:
                f.write(json.dumps(dict(name=name,event='end',time=datetime.now(ZoneInfo('Asia/Jakarta')).isoformat(),exit_code=proc.returncode))+'\n')
            print('END',name,proc.returncode,flush=True)
            if proc.returncode: raise SystemExit(proc.returncode)
