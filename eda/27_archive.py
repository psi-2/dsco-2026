"""Package reviewed deliverables and their provenance, excluding credentials and old GT notebook."""
from pathlib import Path
import json
import hashlib
from zipfile import ZipFile,ZIP_DEFLATED

root=Path('.').resolve()
sources=list(Path('src').glob('*.py'))+list(Path('eda').glob('*.py'))+list(Path('notebooks').glob('*.py'))
Path('outputs/audit/source_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2))
files={Path('requirements-reproduce.txt'),Path('notebooks/final_train_only.ipynb'),
       Path('notebooks/build_final_train_only.py'),Path('notebooks/run_final_notebook.py'),
       Path('src/train_only.py')}
for folder in ['data','docs','outputs/final','outputs/experiments',
               'outputs/eda/13_question_audit','outputs/eda/17_compare_results',
               'outputs/eda/18_presentation_stress','outputs/eda/21_presentation']:
    files.update(p for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
files.update(p for p in Path('eda').glob('*.py') if int(p.name.split('_')[0])>=13)
for filename in ['artifact_audit.json','notebook_execution.json','notebook_execution.log',
                 'requirements-lock.txt','historical_artifacts.json','historical_oof_conditional_metrics.csv','source_hashes.json']:
    files.add(Path('outputs/audit')/filename)
for filename in ['gate.json','ledger.json','post_history.csv','post_limits.json','submit.log']:
    p=Path('outputs/submissions')/filename
    if p.exists():files.add(p)
for p in files:assert p.is_file(),p
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
index=Path('outputs/audit/archive_index.json');index.write_text(json.dumps(hashes,indent=2))
files.add(index)
destination=Path('outputs/dsco_20261031_final.zip')
with ZipFile(destination,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(files):z.write(p,str(p))
with ZipFile(destination) as z:assert z.testzip() is None
print(destination,len(files),'files',destination.stat().st_size,'bytes',hashlib.sha256(destination.read_bytes()).hexdigest())
