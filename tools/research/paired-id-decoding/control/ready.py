"""Release a qualified measurement stage after hashing its compiled inputs and frozen protocol."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
def main(stage):
    assert stage in ('fork','free')
    files=[ROOT/'control'/name for name in ['protocol.md','commission.md','pins.json','predictions.csv','serial.py']]
    files.extend(f for f in (ROOT/stage).rglob('*') if f.is_file() and f.suffix in ('.class','.java','.py','.tsv') and '__pycache__' not in f.parts and 'out' not in f.parts)
    assert any(p.suffix=='.class' for p in files)
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    data=dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,source_hashes=hashes)
    p=ROOT/'control'/f'{stage}-ready.pending'
    p.write_text(json.dumps(data,indent=2)+'\n');p.replace(p.with_suffix('.json'))
if __name__=='__main__':main(sys.argv[1])
