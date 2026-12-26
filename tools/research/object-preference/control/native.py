"""Serial Step 31 hardware phases under the established DynamisGPU lock."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
C=ROOT/'control'
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(p.read_text())
def save(p,v):
    t=p.with_suffix('.pending');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def check_freeze():
    for k,h in read(C/'freeze31.json')['files'].items():
        assert sha(ROOT/k)==h,k
def run(pair,kind,fd):
    check_freeze()
    folder=ROOT/'runs'/f'{pair}-{kind}'
    if folder.is_dir() and (folder/'native-receipt.json').is_file():
        old=read(folder/'native-receipt.json')
        if old['exit']==0:return
        raise ValueError('Preserve failed attempt before retry '+str(folder))
    cmd=[sys.executable,'-B',f'{kind}/phase.py','run',pair,'--out',str(folder)]
    if kind=='cold':cmd+=['--fits',str(ROOT/'runs'/f'{pair}-fit')]
    started=now();t=time.monotonic()
    save(C/'state.json',dict(phase=kind,pair=pair,utc=started))
    print(f'{started} {pair} {kind}',flush=True)
    run=subprocess.run(cmd,cwd=ROOT,pass_fds=(fd,))
    assert folder.is_dir()
    result=dict(pair=pair,phase=kind,started=started,ended=now(),seconds=time.monotonic()-t,exit=run.returncode,argv=cmd)
    save(folder/'native-receipt.json',result)
    records=read(C/'jobs.json') if (C/'jobs.json').is_file() else []
    records.append(result);save(C/'jobs.json',records)
    run.check_returncode()
    check_freeze()
def main():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    run('bell','fit',fd)
    g=read(ROOT/'runs/bell-fit/gate.json')
    passed=all(g['orders'][o][s]>0 for o in ['AB','BA'] for s in ['a','b'])
    assert passed==g['qualified']
    save(C/'dev-release.json',dict(utc=now(),source_sha256=sha(ROOT/'runs/bell-fit/gate.json'),release_fresh=passed,developer_case='bell',criterion='positive correct-minus-foil final full-object margins on both IDs in both orders'))
    pairs=['bell']+[f'p{i}' for i in range(1,9)] if passed else ['bell']
    for p in pairs[1:]:run(p,'fit',fd)
    frozen={p:{f.relative_to(ROOT/'runs'/f'{p}-fit').as_posix():sha(f) for f in sorted((ROOT/'runs'/f'{p}-fit').rglob('*.bin'))} for p in pairs}
    assert all(len(h)>=12 for h in frozen.values())
    save(C/'snapshots-before-cold.json',dict(utc=now(),pairs=frozen))
    for p in pairs:run(p,'cold',fd)
    for p,h in frozen.items():
        for k,want in h.items():
            assert sha(ROOT/'runs'/f'{p}-fit'/k)==want,k
    save(C/'completed.json',dict(utc=now(),hardware_pairs=pairs,fresh_released=passed,adapters_unchanged_by_evaluation=True))
    print('Hardware complete.',flush=True)
if __name__=='__main__':main()
