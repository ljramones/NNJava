"""Seal the experiment inputs and training rule, leaving future outputs outside the manifest."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert (ROOT/'data/p8/teach.jsonl').is_file()
    assert (ROOT/'fit/phase.py').is_file()
    assert (ROOT/'control/native.py').is_file()
    include=[]
    for part in ['control','data','fit','score']:
        base=ROOT/part
        for p in sorted(base.rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or 'classes' in p.parts or 'results' in p.parts or p.name.startswith('.') or p.name.endswith('-ready'):continue
            if p.suffix not in ('.md','.py','.java','.json','.jsonl','.tsv','.csv') and p.name!='SHA256SUMS':continue
            if p.name in ('freeze31.json','jobs.json','state.json','completed.json','dev-release.json','snapshots-before-cold.json'):continue
            include.append(p)
    include.extend(sorted((ROOT/'cold').glob('*.java')))
    include.extend(ROOT/'cold'/name for name in ('phase.py','pinned-runtime.json','runtime.json'))
    include.extend(ROOT/'audit'/name for name in ('gradient_reference.py','reference-gradient.json'))
    fields={p.relative_to(ROOT).as_posix():digest(p) for p in include}
    d=ROOT/'control/freeze31.json'
    with d.open('x') as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),files=fields),f,indent=2);f.write('\n')
    print(len(fields),'frozen files,',digest(d))
if __name__=='__main__':main()
