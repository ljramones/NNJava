"""Seal the fixed training/evaluation protocol and all eligible code and fixtures before fitting."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    dirs=['data','score','cold','fit','control','bell']
    files={}
    for top in dirs:
        for p in sorted((ROOT/top).rglob('*')):
            rel=p.relative_to(ROOT)
            if not p.is_file() or any(k in ('out','__pycache__','development','reserved','scratch') for k in rel.parts):continue
            if rel.parts[0]=='control' and p.name not in ('protocol.md','commission.md','serial.py','runtime.json','freeze.py','release.py'):continue
            if rel.parts[0]=='data' and any(s.startswith('r') and s[1:].isdigit() for s in rel.parts):raise RuntimeError('Premature reserved document')
            if p.suffix in ('.py','.java','.class','.json','.jsonl','.tsv','.md','.txt'):
                files[rel.as_posix()]=sha(p)
    assert all(any(k.startswith(x+'/') for k in files) for x in dirs)
    assert all(any(k.startswith(x+'/') and k.endswith('.class') for k in files) for x in ('fit','cold','bell'))
    assert all(f'data/d{i}/teach.jsonl' in files for i in range(1,5))
    assert 'score/grade.py' in files and 'score/no_list.py' in files
    out=ROOT/'control/frozen.json';tmp=out.with_suffix('.pending')
    assert not out.exists()
    tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),base='e4c697aeb1301330cffc52b45db8a3c06b242a16',files=files),indent=2)+'\n')
    tmp.replace(out)
    print(f'Sealed {len(files)} files.')
if __name__=='__main__':main()
