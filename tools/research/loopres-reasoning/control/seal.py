"""Prepare a monotonic freeze for each stage; hash the held panel without supplying it to inference."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; C=ROOT/'control'

def sha(p):
    with p.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()
def members(stage):
    dirs=('models','control') if stage=='qualify' else ('models','control','data','runner','score')
    for name in dirs:
        for p in sorted((ROOT/name).rglob('*')):
            rel=p.relative_to(ROOT)
            if not p.is_file() or p.is_symlink() or '__pycache__' in rel.parts or any(v.startswith('.') for v in rel.parts):
                continue
            if p.suffix in ('.pyc','.log','.pending','.zip','.gguf','.bin','.safetensors','.pt','.pth'):
                continue
            if 'out' in rel.parts or 'results' in rel.parts or 'qualification' in rel.parts or p.name in ('hardware-complete.json',):
                continue
            if p.parent==C and any(s in p.name for s in ('-attempt-','-exit.json','-plan.json')):
                continue
            yield p, rel
def seal(stage,argv):
    target=C/(stage+'-plan.json')
    if target.exists():
        raise RuntimeError('Freeze already exists: '+str(target))
    if not argv or not Path(argv[0]).exists() or not (ROOT/argv[2]).is_file():
        raise ValueError(f'Expected interpreter, -B, script and args, got {argv}')
    sealed={r.as_posix():sha(p) for p,r in members(stage)}
    if stage=='evaluate':
        assert 'data/sealed/held.jsonl' in sealed and 'data/keys/held.jsonl' in sealed
    plan=dict(frozen=datetime.now(timezone.utc).isoformat(),base='129232a7cd3ef9ea6ba8ca6c5acbbd7d8022d137',argv=argv,files=sealed)
    pending=target.with_suffix('.pending');pending.write_text(json.dumps(plan,indent=2)+'\n');pending.replace(target)
    print(stage,len(sealed),'frozen inputs')
if __name__=='__main__':
    import sys
    seal(sys.argv[1],sys.argv[2:])
