"""Compile and run the four Step 35 lifecycles against the pinned packaged runtime."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / 'runs'
OLD = Path('/private/tmp/nnjava-step34/control/runtime.json')

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2)+'\n')

def inputs():
    return [ROOT/'app/ExactRecords.java', HERE/'Probe35.java', HERE/'run.py', HERE/'README.md',
            *(ROOT/'data'/n for n in ('ingest.tsv','update.tsv','direct-v1.tsv','direct-v2.tsv','requests.tsv')),
            *sorted((HERE/'classes').glob('*.class'))]

def prepare():
    pin = read(OLD)
    for jar, target in pin['jars'].items():
        assert sha(Path(jar)) == target, jar
    classes = HERE/'classes'
    classes.mkdir(exist_ok=True)
    cmd = [str(Path(pin['java']).with_name('javac')), '--release','25','-cp',os.pathsep.join(pin['jars']),
           '-d',str(classes),str(ROOT/'app/ExactRecords.java'),str(HERE/'Probe35.java')]
    subprocess.run(cmd, check=True)
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in inputs()}
    write(HERE/'pins.json',dict(runtime=pin, files=hashes, compile_command=cmd))
    print('Prepared',len(hashes),'pinned inputs and class files.', flush=True)

def run():
    fd = int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    expected = Path(tempfile.gettempdir()) / f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd), expected.stat()), 'wrong lock'
    spec = read(HERE/'pins.json')
    runtime = spec['runtime']
    for k,h in spec['files'].items(): assert sha(ROOT/k) == h, k
    for k,h in runtime['jars'].items(): assert sha(Path(k)) == h, k
    assert sha(Path(runtime['fixed_model'])) == runtime['checkpoint_sha256']
    store = RUNS/'record-store'
    cp = os.pathsep.join([str(HERE/'classes'),*runtime['jars']])
    for stage in ('ingest','baseline','reopened','warm'):
        path = RUNS/stage
        path.mkdir()
        args = [runtime['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',cp,'Probe35',
                runtime['fixed_model'],str(store),str(ROOT/'data'),str(path),stage]
        start = time.monotonic_ns()
        begin = datetime.now(timezone.utc).isoformat()
        print(begin,stage,flush=True)
        with (path/'native.log').open('w') as stdout:
            proc = subprocess.run(args,stdout=stdout,stderr=subprocess.STDOUT,pass_fds=(fd,))
        rc = dict(stage=stage, exit=proc.returncode, started_utc=begin, ended_utc=datetime.now(timezone.utc).isoformat(),
                  process_ns=time.monotonic_ns()-start, command=args)
        if proc.returncode == 0:
            rc['files'] = {p.name:sha(p) for p in sorted(path.iterdir()) if p.is_file()}
            rc['pid'] = read(path/'lifecycle.json')['pid']
        write(path/'receipt.json',rc)
        with (RUNS/'stages.jsonl').open('a') as f: f.write(json.dumps(rc)+'\n')
        if proc.returncode != 0: print((path/'native.log').read_text()[-1500:],flush=True)
        proc.check_returncode()
        print(rc['ended_utc'],stage,'exit 0',flush=True)
    stage_rows = [json.loads(s) for s in (RUNS/'stages.jsonl').read_text().splitlines()]
    assert len({r['pid'] for r in stage_rows}) == 4
    assert all(a['ended_utc']<=b['started_utc'] for a,b in zip(stage_rows,stage_rows[1:]))
    for k,h in spec['files'].items(): assert sha(ROOT/k) == h, k
    write(RUNS/'complete.json',dict(stages=4,hash=sha(RUNS/'stages.jsonl'),
                                     pids=[r['pid'] for r in stage_rows],
                                     ended_utc=datetime.now(timezone.utc).isoformat()))
if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('prepare','run'))
    m=cli.parse_args().mode
    (prepare if m=='prepare' else run)()
