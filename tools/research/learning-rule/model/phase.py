"""Run one local inference or adapter fit under the inherited common benchmark lock."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'pinned-runtime.json'
V=json.loads(BASE.read_text())
CHECKPOINT=Path(V['fixed_model'])
JAVA=V['java']
JARS=list(V['jars'])
GGUF_SHA=V['checkpoint_sha256']
SYSTEM='Follow the requested answer format. Give only the answer.'
OLD='Answer the question with a single color word. Give your best answer. Do not explain.'

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def save(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')

def template(row,reference):
    system=OLD if row['format']=='bridge' else SYSTEM
    return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'+system+
        '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: '+row['case_id']+
        '\nReference: '+(reference or '(none provided)')+'\nQuestion: '+row['question']+
        '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')

def jobs(rows,mode,dst):
    def encode(s):return base64.b64encode(s.encode()).decode()
    seen=set()
    with dst.open('x') as out:
        for row in rows:
            required={'id','case_id','question','format'}
            if not required.issubset(row) or row['id'] in seen or not row['question'].strip():raise ValueError('Malformed or duplicate input record')
            seen.add(row['id'])
            if mode!='student' and not row.get('source','').strip():raise ValueError('No source for teacher')
            student=encode(template(row,None)) if mode!='source' else ''
            source=encode(template(row,row['source'])) if mode!='student' else ''
            quota=row.get('quota',0)
            if type(quota) is not int or not 0 <= quota <=128:raise ValueError('Bad row quota')
            out.write('\t'.join([row['id'],row['format'],student,source,str(quota)])+'\n')

def utc():return datetime.now(timezone.utc).isoformat()

def run(a):
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lockfile=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    if not os.path.samestat(os.fstat(fd),lockfile.stat()):raise RuntimeError('Incorrect lock')
    if a.load and (a.mode=='source' or a.mode=='train' and a.arm.startswith('diag-')):raise RuntimeError('Frozen teacher and independent diagnostic initialization required')
    if a.lr<=0 or a.lr>1 or not 0<=a.threshold<=0.693148:raise ValueError('invalid hyperparameters')
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise RuntimeError(f'Nonempty output {out}')
    records=[json.loads(v) for v in a.input.read_text().splitlines() if v.strip()]
    if not records:raise ValueError('No input rows')
    jp=out/'jobs.tsv'
    jobs(records,a.mode,jp)
    arm=a.arm if a.mode=='train' else a.mode
    cmd=[JAVA,'--enable-native-access=ALL-UNNAMED','-Xmx3g','-cp',os.pathsep.join([str(ROOT/'classes'),*JARS]),'Step28',str(CHECKPOINT),str(jp),str(out),a.mode,arm,str(a.epochs),str(a.short_quota),str(a.long_quota),str(a.cap),str(a.threshold),str(a.lr),str(a.load.resolve()) if a.load else '-',str(a.probe_after).lower()]
    env={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    save(out/'command.json',dict(options=env,command=cmd,started=utc(),checkpoint_sha256=GGUF_SHA,input_sha256=digest(a.input),input_adapter_sha256=digest(a.load) if a.load else None,jobs_sha256=digest(jp),jobs=len(records),sources={p.name:digest(p) for p in (ROOT/'Adapter.java',ROOT/'Step28.java',ROOT/'phase.py')},classes={p.name:digest(p) for p in sorted((ROOT/'classes').glob('*.class'))}))
    start=time.monotonic()
    with (out/'java.log').open('x') as log:
        p=subprocess.run(['/usr/bin/time','-l',*cmd],stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
    elapsed=time.monotonic()-start
    if p.returncode:
        save(out/'failure.json',dict(exit=p.returncode,elapsed=elapsed))
        print((out/'java.log').read_text()[-3000:],file=sys.stderr);raise SystemExit(p.returncode)
    lines=lambda n:[json.loads(v) for v in (out/n).read_text().splitlines() if v.strip()]
    answers=lines('answers.jsonl');positions=lines('positions.jsonl')
    assert len(answers)==len(records)*a.epochs
    assert len(positions)==sum(r['positions'] for r in answers)
    if a.mode=='train':
        budgets={row['id']:row.get('quota') or (a.short_quota if row['format']=='short' else a.long_quota) for row in records}
        assert all(r['loss_positions']==budgets[r['id']] for r in answers)
        assert sum(p['loss_weight'] for p in positions)==sum(r['loss_positions'] for r in answers)
        assert all((out/n).is_file() for n in ['start.bin','midpoint.bin','adapter.bin'])
        assert all(r['update_after']==i+1 for i,r in enumerate(answers))
    peak={}
    for line in (out/'java.log').read_text().splitlines():
        for name in ('maximum resident set size','peak memory footprint'):
            if line.strip().endswith(name):peak[name]=int(line.split()[0])
    assert 'maximum resident set size' in peak
    keys=('positions','loss_positions','rollouts','teacher_selections','kl_sum','student_prefills','source_prefills','student_prefill_tokens','source_prefill_tokens','student_decode_calls','source_decode_calls','student_model_ns','source_model_ns','hidden_readback_ns','optimizer_ns','elapsed_ns')
    totals={k:sum(r[k] for r in answers) for k in keys}
    save(out/'complete.json',dict(exit=0,ended=utc(),elapsed_seconds=elapsed,peak_bytes=peak,rows=len(answers),updates=len(answers) if a.mode=='train' else 0,totals=totals,adapter_sha256=digest(out/'adapter.bin') if a.mode=='train' else None,snapshot_sha256={n:digest(out/n) for n in ('start.bin','midpoint.bin','adapter.bin')} if a.mode=='train' else {}))
    print(f'Completed {out} in {elapsed:.1f}s ({len(answers)} rows, {len(positions)} positions)')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['student','source','train'],required=True);p.add_argument('--arm',choices=['parent','later','diag-full','diag-early'],default='parent')
    p.add_argument('--epochs',type=int,default=1);p.add_argument('--short-quota',type=int,default=2);p.add_argument('--long-quota',type=int,default=12);p.add_argument('--cap',type=int,default=32)
    p.add_argument('--lr',type=float,default=.02);p.add_argument('--threshold',type=float,default=.1537331602632246)
    p.add_argument('--load',type=Path);p.add_argument('--probe-after',action='store_true')
    run(p.parse_args())
