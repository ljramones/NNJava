"""Independently check the scored development endpoint before materializing any reserved inputs."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import subprocess
import sys
R=Path(__file__).resolve().parents[1]
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,value):
    out=R/'control'/name;temp=out.with_suffix('.pending');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(out)
def main():
    d=R/'score/development/verdict.json'
    v=json.loads(d.read_text())
    assert v['document_ids']==['d1','d2','d3','d4'] and (d.parent/'labels-freeze.json').is_file()
    ok=all(v['orders'][o]['fivefold']-v['orders'][o]['ordinary']>=1 for o in ['AB','BA'])
    assert ok==v['qualifies']
    save('development-gate.json',dict(utc=now(),release_reserved=ok,verdict_sha256=sha(d),orders=v['orders']))
    if ok:
        subprocess.run([sys.executable,'-B','data/build.py','reserved'],cwd=R,check=True)
        files={str(p.relative_to(R)):sha(p) for p in sorted((R/'data').glob('r[1-8]/*.jsonl'))}
        assert len(files)==24
        save('reserved-ready.json',dict(utc=now(),files=files))
if __name__=='__main__':main()
