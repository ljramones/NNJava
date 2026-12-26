"""Run both inference phases on the same held benchmark lock. Enforce the historical gate."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
def now():return datetime.now(timezone.utc).isoformat()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def archive(name,data):
    (ROOT/'control'/name).write_text(json.dumps(data,indent=2)+'\n')
def check_freeze():
    freeze=json.loads((ROOT/'control/freeze.json').read_text())
    for k,v in freeze['files'].items():
        assert digest(ROOT/k)==v,k
def main():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    check_freeze()
    receipts=[]
    start=now()
    for phase in ['anchors','clear']:
        src=ROOT/'runs'/phase
        before=now();t=time.monotonic()
        cmd=[sys.executable,'-B','model/phase.py','run',phase,'--out',str(src)]
        p=subprocess.run(cmd,cwd=ROOT,pass_fds=(fd,))
        receipts.append(dict(phase=phase,started=before,ended=now(),seconds=time.monotonic()-t,exit=p.returncode,argv=cmd))
        archive('hardware.json',dict(started=start,ended=now(),pid=os.getpid(),phases=receipts))
        p.check_returncode()
        if phase=='anchors':
            subprocess.run([sys.executable,'-B','audit/anchors.py'],cwd=ROOT,check=True)
        check_freeze()
    subprocess.run([sys.executable,'-B','control/weights.py'],cwd=ROOT,check=True)
    archive('completed.json',dict(started=start,ended=now(),phases=2,optimizer_steps=0))
if __name__=='__main__':main()
