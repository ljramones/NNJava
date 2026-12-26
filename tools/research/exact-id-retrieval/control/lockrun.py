"""Start the preregistered inference run, validating the input freeze on both sides."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
C = ROOT/'control'

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def put(path, value):
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)

def seal():
    result = {}
    for folder in ('app','native','data','score','control'):
        for file in sorted((ROOT/folder).rglob('*')):
            rel=file.relative_to(ROOT)
            if not file.is_file() or file.is_symlink() or '__pycache__' in rel.parts:
                continue
            if file.suffix in ('.pyc','.pending') or file.name in ('freeze.json','native-exit.json','native-controller.log'):
                continue
            result[rel.as_posix()] = sha(file)
    if (C/'freeze.json').exists():
        raise RuntimeError('A freeze already exists')
    assert (ROOT/'native/run.py').is_file() and any(k.startswith('score/') and k.endswith('.py') for k in result)
    assert any(k.startswith('data/') and k.endswith('.tsv') for k in result)
    assert any(k.startswith('native/') and k.endswith('.class') for k in result)
    put(C/'freeze.json',dict(at=utc(),base='7793913333617a287f1303ae037e04a7e005db08',files=result))

def verify():
    frozen=json.loads((C/'freeze.json').read_text())
    for rel,h in frozen['files'].items():
        if sha(ROOT/rel)!=h:
            raise RuntimeError('Frozen file changed: '+rel)

def run():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),lock.stat())
    verify()
    args=[sys.executable,'-B','native/run.py','run']
    started=utc();t=time.monotonic()
    with (C/'native-controller.log').open('w') as f:
        result=subprocess.run(args,cwd=ROOT,pass_fds=(fd,),stdout=f,stderr=subprocess.STDOUT)
    put(C/'native-exit.json',dict(started=started,ended=utc(),seconds=time.monotonic()-t,command=args,exclusive_lock=str(lock),exit=result.returncode))
    result.check_returncode()
    verify()
    print('Native suite completed under the benchmark lock and input hashes matched.',flush=True)

if __name__=='__main__':
    {'seal':seal,'verify':verify,'run':run}[sys.argv[1]]()
