"""Timestamp the experiment specification and development operating point before confirmation."""
import json,hashlib,datetime,sys
from pathlib import Path
root=Path(__file__).resolve().parent.parent
phase=sys.argv[1]; assert phase in ['pre-dev','pre-fresh','post']
sources=[root/'control/commission.md',root/'control/runner.py']
for d in ['data','model','repair','score']:
    sources+=[p for p in (root/d).iterdir() if p.is_file() and (p.suffix in ('.py','.java') or p.name in ['SHA256SUMS','protocol.json','design.json','frozen-tau.json','frozen-rate.json','protocol-addendum.json','fixed-controls.json','calibration.jsonl'])]
files={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files,results_already_present=sorted(p.name for p in (root/'model/results').glob('*') if p.is_dir()),queue=[p.name for p in sorted((root/'control/queue').glob('*.done.json'))])
with (root/'audit'/('snapshot-'+phase+'.json')).open('x') as f:json.dump(out,f,indent=2);f.write('\n')
