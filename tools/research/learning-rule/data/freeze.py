from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[R/f for f in ('fixture.py','grade.py','select.py','protocol.md')]
for d in ('qual','development','fresh'): files+=sorted((R/d).glob('*.jsonl'))
p=R/'SHA256SUMS'
if p.exists():raise FileExistsError('already frozen')
p.write_text(''.join(sha(f)+'  '+str(f.relative_to(R))+'\n' for f in sorted(files)))
print(sha(p))
