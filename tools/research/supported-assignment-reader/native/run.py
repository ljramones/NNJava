"""Prepare the fixed paired schedule and run two JVMs under the machine's existing GPU lock."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUNS=ROOT/'runs'
PREVIOUS=Path('/private/tmp/nnjava-step35')
D=ROOT/'data'

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')

def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def inputs():
    return [*sorted((HERE/'base').glob('*.java')),HERE/'Probe36.java',HERE/'NativeCheck.java',HERE/'README.md',
            HERE/'run.py',HERE/'schedule.tsv',*(D/n for n in ('ingest.tsv','update.tsv','jobs.tsv')),*sorted((HERE/'classes').glob('*.class'))]

def schedule():
    jobs=[l.split('\t') for l in (D/'jobs.tsv').read_text().splitlines()]
    rows={k:(phase,rid,question64) for k,phase,rid,question64 in jobs}
    assert len(rows)==len(jobs)==272
    assert Counter(v[0] for v in rows.values())=={'v1':224,'live':24,'reopened':24}
    tables=[]
    def add(mode,phase,pair):
        for vi,view in enumerate(['w0i0','w0i1','w1i0','w1i1','matched_none']+([] if pair[0]=='f' else ['archive_none'])):
            # Balance arm order within each document and question independently; alternate which ID starts.
            reverse=(int(pair[1:])+vi)%2
            sides='ba' if reverse else 'ab'
            for ix,side in enumerate(sides):
                key=f'{phase}-{pair}-{side}-{view}'
                assert rows[key][0]==phase
                tables.append((mode,key,phase,'baseline' if ix==0 else 'candidate'))
    for pair in ['p2','p7']:
        add('initial','v1',pair)
    for pair in ['p2','p7']:
        add('initial','live',pair)
    for pair in ['d1','d2','d3','d4','p1','p3','p4','p5','p6','p8']:
        add('initial','v1',pair)
    for pair in ['p2','p7']:
        add('reopened','reopened',pair)
    for i in range(1,9):
        add('reopened','v1',f'f{i}')
    assert set(rows)==set(x[1] for x in tables) and len(tables)==len(rows)
    assert tables[0][1]=='v1-p2-a-w0i0'
    (HERE/'schedule.tsv').write_text(''.join('\t'.join(x)+'\n' for x in tables))

def prepare():
    pinned=read(PREVIOUS/'native/pins.json')
    runtime=pinned['runtime']
    bases={'ExactRecords.java':'app/ExactRecords.java','Probe35.java':'native/Probe35.java'}
    for name,orig in bases.items():
        assert sha(HERE/'base'/name)==pinned['files'][orig]
    for jar,h in runtime['jars'].items():
        assert sha(Path(jar))==h
    schedule()
    classes=HERE/'classes';classes.mkdir(exist_ok=True)
    javac=Path(runtime['java']).with_name('javac')
    cmd=[str(javac),'--release','25','-cp',os.pathsep.join(runtime['jars']),'-d',str(classes),
         *map(str,sorted((HERE/'base').glob('*.java'))),str(HERE/'Probe36.java'),str(HERE/'NativeCheck.java')]
    subprocess.run(cmd,check=True)
    cp=os.pathsep.join([str(classes),*runtime['jars']])
    check=subprocess.run([runtime['java'],'-cp',cp,'NativeCheck',str(HERE/'schedule.tsv'),str(D/'jobs.tsv')],capture_output=True,text=True,check=True)
    write(HERE/'pins.json',dict(runtime=runtime,base='15c2e4aa4c97d0b5097d1515846c35cea29fccc0',baseline_classes_sources=bases,
         files={str(p.relative_to(ROOT)):sha(p) for p in inputs()},compile=cmd,offline_test_stdout=check.stdout))
    print(check.stdout.strip())

def run():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']); lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),lock.stat())
    pins=read(HERE/'pins.json');runtime=pins['runtime']
    for k,v in pins['files'].items(): assert sha(ROOT/k)==v,k
    for k,v in runtime['jars'].items(): assert sha(Path(k))==v,k
    assert sha(Path(runtime['fixed_model']))==runtime['checkpoint_sha256']
    RUNS.mkdir(exist_ok=True)
    cp=os.pathsep.join([str(HERE/'classes'),*runtime['jars']])
    all_receipts=[]
    for mode in ['initial','reopened']:
        out=RUNS/mode;out.mkdir()
        cmd=[runtime['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',cp,'Probe36',runtime['fixed_model'],
             str(RUNS/'record-store'),str(D),str(HERE/'schedule.tsv'),str(out),mode]
        started=datetime.now(timezone.utc).isoformat();t=time.monotonic_ns()
        print(started,mode,flush=True)
        with (out/'native.log').open('w') as f:
            p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,))
        receipt=dict(stage=mode,started_utc=started,ended_utc=datetime.now(timezone.utc).isoformat(),process_ns=time.monotonic_ns()-t,
                     exit=p.returncode,command=cmd,files={x.name:sha(x) for x in out.iterdir() if x.is_file()})
        if p.returncode==0:
            receipt['pid']=read(out/'lifecycle.json')['pid']
        write(out/'receipt.json',receipt)
        with (RUNS/'stages.jsonl').open('a') as sink:
            sink.write(json.dumps(receipt)+'\n')
        if p.returncode:
            print((out/'native.log').read_text()[-1300:])
        p.check_returncode()
        all_receipts.append(receipt)
    assert all_receipts[0]['pid']!=all_receipts[1]['pid'] and all_receipts[0]['ended_utc']<=all_receipts[1]['started_utc']
    for k,v in pins['files'].items(): assert sha(ROOT/k)==v,k
    write(RUNS/'complete.json',dict(stages=2,sha256=sha(RUNS/'stages.jsonl'),pids=[r['pid'] for r in all_receipts],ended_utc=datetime.now(timezone.utc).isoformat()))
if __name__=='__main__':
    {'prepare':prepare,'run':run}[sys.argv[1]]()
