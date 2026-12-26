"""Execute only the two commissioned Metal measurements, serially, with one inherited benchmark lock."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    for stage in ('fork','free'):
        ticket=ROOT/'control'/f'{stage}-ready.json'
        while not ticket.exists():time.sleep(0.5)
        spec=json.loads(ticket.read_text())
        for file,h in spec['source_hashes'].items():assert sha(ROOT/file)==h,file
        command=[sys.executable,'-B',str(ROOT/stage/'run.py'),'run']
        t=time.monotonic();start=utc()
        print(start,stage,flush=True)
        with (ROOT/'control'/f'{stage}.log').open('a') as out:
            p=subprocess.run(command,cwd=ROOT,pass_fds=(fd,),stdout=out,stderr=subprocess.STDOUT)
        receipt=dict(phase=stage,argv=command,start=start,end=utc(),seconds=time.monotonic()-t,exit=p.returncode)
        with (ROOT/'control/stages.jsonl').open('a') as f:print(json.dumps(receipt),file=f)
        print(receipt,flush=True)
        p.check_returncode()
if __name__=='__main__':main()
