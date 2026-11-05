"""Run one modelling experiment at a time, on predeclared nested grouped folds."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
from src.train_only import run_nested

if __name__ == '__main__':
    if datetime.now(ZoneInfo('Asia/Jakarta')).date().isoformat()!='2026-10-31':
        raise SystemExit('Authorized experiment date ended')
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=['lgb','cat','lgb_expert','mlp'], required=True)
    p.add_argument('--mode', choices=['raw','clean','clean_rank','motif','motif_rank'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--legacy', action='store_true')
    args = p.parse_args()
    name = f'{args.kind}_{args.mode}_{args.seed}' + ('_legacy' if args.legacy else '')
    out = Path('outputs/experiments') / name
    if (out/'summary.json').exists():
        raise SystemExit('Completed experiment exists; use its archived evidence.')
    run_nested(pd.read_csv('data/train.csv'), pd.read_csv('data/test.csv'),
               args.kind, args.mode, args.seed, out, args.legacy)
