"""Seal prepared stimuli, expected anchors, design, legacy grading rule, model and checkpoint pins."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def save():
    files=[p for p in sorted((ROOT/'data').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.')]
    for name in ['control/commission.md','control/checkpoints.json','control/weights.py','control/native.py','control/freeze.py','audit/anchors.py',
                 'score/criteria.md','score/grade.py','score/blind.py','score/test_blind.py','score/SHA256SUMS',
                 'model/phase.py','model/Evaluate30.java','model/Adapter.java','model/Step28.java','model/pinned-runtime.json']:
        files.append(ROOT/name)
    for name in ('inputs.jsonl','keys.jsonl','anchor-reference.jsonl'):
        assert ROOT/'data'/name in files
    data={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    out=ROOT/'control/freeze.json'
    with out.open('x') as dst:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),base='cfd8829a7c7ff2e59127541cfc031f48f115f72a',files=data),dst,indent=2)
        dst.write('\n')
    print('Frozen', len(files), 'files',hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':save()
