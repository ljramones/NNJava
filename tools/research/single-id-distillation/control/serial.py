"""Run commissioned stages one at a time under the shared M4 benchmark lock. Never train on Bell."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
C=ROOT/'control'
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def wait(file):
    while not file.is_file():time.sleep(.5)
    return json.loads(file.read_text())
def verify(seal):
    for k,h in seal['files'].items():
        if sha(ROOT/k)!=h:raise RuntimeError(f'Frozen input changed: {k}')
def step(name,*args):
    start=now();t=time.monotonic()
    print(start,name,flush=True)
    runs=C/'stages.jsonl'
    old=[json.loads(x) for x in runs.read_text().splitlines()] if runs.exists() else []
    if any(r['stage']==name and r['exit']==0 for r in old):return
    with (C/(name+'.log')).open('a') as sink:
        cmd=[sys.executable,'-B',*map(str,args)]
        p=subprocess.run(cmd,cwd=ROOT,stdout=sink,stderr=subprocess.STDOUT,pass_fds=(int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']),))
    receipt=dict(stage=name,argv=cmd,started=start,ended=now(),seconds=time.monotonic()-t,exit=p.returncode)
    with runs.open('a') as out:out.write(json.dumps(receipt)+'\n')
    print(receipt,flush=True)
    p.check_returncode()
def main():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    step('bell-replay','bell/run.py','run')
    assert json.loads((ROOT/'bell/out/checks.json').read_text())['triplet_reproduced']
    seal=wait(C/'frozen.json')
    def execute(docs):
        for d in docs:
            verify(seal)
            step(d+'-fit','fit/run.py','run',d)
            before={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'runs'/(d+'-fit')).rglob('*.bin'))}
            (C/(d+'-pre-cold.json')).write_text(json.dumps(before,indent=2)+'\n')
            step(d+'-cold','cold/run.py','run',d)
            verify(dict(files=before));verify(seal)
    execute([f'd{i}' for i in range(1,5)])
    gate=wait(C/'development-gate.json')
    if gate['release_reserved']:
        reserved=wait(C/'reserved-ready.json');verify(reserved)
        execute([f'r{i}' for i in range(1,9)])
    (C/'hardware-complete.json').write_text(json.dumps(dict(time=now(),release_reserved=gate['release_reserved']))+'\n')
if __name__=='__main__':main()
