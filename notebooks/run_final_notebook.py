"""Run the standalone notebook in a fresh local kernel and retain executed outputs."""
from pathlib import Path
import os
import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'notebooks/final_train_only.ipynb'
kernel_root=Path('/tmp/dsco-jupyter/share/jupyter')
kernel=kernel_root/'kernels/dsco-local'
kernel.mkdir(parents=True,exist_ok=True)
(kernel/'kernel.json').write_text(json.dumps(dict(
    argv=[str(ROOT/'.venv/bin/python'),'-m','ipykernel_launcher','-f','{connection_file}'],
    display_name='DSCO local',language='python')))
os.environ['JUPYTER_PATH']=str(kernel_root)
os.environ['JUPYTER_RUNTIME_DIR']='/tmp/dsco-jupyter/runtime'
os.environ['IPYTHONDIR']='/tmp/dsco-ipython'
os.environ['MPLCONFIGDIR']='/tmp/dsco-mpl'
os.environ['OMP_NUM_THREADS']='8'
os.environ['OPENBLAS_NUM_THREADS']='8'
started=datetime.now(ZoneInfo('Asia/Jakarta')).isoformat();tick=time.monotonic()
nb=nbformat.read(path,as_version=4)

def before(**kwargs):
    print('START cell',kwargs['cell_index'],flush=True)

def after(**kwargs):
    print('DONE cell',kwargs['cell_index'],flush=True)
    nbformat.write(nb,path)

client=NotebookClient(nb,timeout=7200,kernel_name='dsco-local',
    resources={'metadata':{'path':str(ROOT)}},on_cell_start=before,on_cell_executed=after)
try:
    client.execute()
finally:
    nbformat.write(nb,path)
result=dict(started_wib=started,ended_wib=datetime.now(ZoneInfo('Asia/Jakarta')).isoformat(),
            seconds=time.monotonic()-tick,executed_code_cells=sum(c.cell_type=='code' for c in nb.cells),
            errors=[o for c in nb.cells for o in c.get('outputs',[]) if o.output_type=='error'])
(ROOT/'outputs/audit/notebook_execution.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
