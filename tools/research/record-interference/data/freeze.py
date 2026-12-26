from pathlib import Path
import hashlib,json
from datetime import datetime,timezone
r=Path(__file__).resolve().parent
files=[r/p/n for p in ('bell','p1','p2','p3','p4') for n in ('teach.jsonl','eval.jsonl','eval-keys.jsonl')]+[r/n for n in ('fixture.py','grade.py','bell-mapping.json','audit_bell.py','fixture-audit.json','decision-protocol.md')]
manifest=r/'SHA256SUMS'
s=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(r))+'\n' for p in sorted(files))
if manifest.exists():assert manifest.read_text()==s
else:
    manifest.write_text(s)
    (r/'freeze.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),sha256=hashlib.sha256(s.encode()).hexdigest(),files=len(files)),indent=2)+'\n')
print(hashlib.sha256(s.encode()).hexdigest())
