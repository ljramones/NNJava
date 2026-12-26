"""One advisory lock over qualification, calibration, and sealed held-out execution."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT/'control'
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return json.loads(p.read_text())
def write(p,data):
    tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)
def now():
    return datetime.now(timezone.utc).isoformat()
def wait(p):
    while not p.exists():
        time.sleep(.5)
    return read(p)
def verify(files):
    for name,expected in files.items():
        if sha(ROOT/name)!=expected:
            raise RuntimeError('Frozen input changed: '+name)
def step(stage,plan,fd):
    verify(plan['files'])
    path=CONTROL/(stage+'-exit.json')
    journal=CONTROL/(stage+'-controller.log')
    attempt=1
    while (CONTROL/(stage+'-attempt-'+str(attempt)+'.json')).exists():
        attempt+=1
    if path.is_file() and read(path)['exit']==0:
        return
    args=plan['argv']
    start=now();clock=time.monotonic()
    with journal.open('a') as log:
        log.write(start+' '+repr(args)+'\n');log.flush()
        p=subprocess.run(args,cwd=ROOT,pass_fds=(fd,),stdout=log,stderr=subprocess.STDOUT)
    receipt=dict(started=start,ended=now(),seconds=time.monotonic()-clock,exit=p.returncode,command=args,attempt=attempt)
    write(CONTROL/(stage+'-attempt-'+str(attempt)+'.json'),receipt);write(path,receipt)
    print(stage,receipt['exit'],receipt['seconds'],flush=True)
    p.check_returncode();verify(plan['files'])
def main():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),lock.stat())
    start=now()
    for stage in ('qualify','evaluate'):
        # The controller may wait for the next freeze while the preceding stage runs.
        plan=wait(CONTROL/(stage+'-plan.json'))
        step(stage,plan,fd)
    write(CONTROL/'hardware-complete.json',dict(started=start,ended=now(),lock=str(lock),exit=0))
if __name__=='__main__':main()
