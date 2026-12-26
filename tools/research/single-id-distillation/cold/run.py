"""Reload frozen Step 34 heads and evaluate with disjoint student, teacher and source inputs."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=Path('/private/tmp/nnjava-step31/cold')
STUDENTS=('ordinary','fivefold')
ORDERS=('AB','BA')
VIEWS=('teaching','listed','listed_rev','no_list')

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s]
def save(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def stamp():return datetime.now(timezone.utc).isoformat()
def b64(s):return base64.b64encode(s.encode()).decode()
def tsv(p,table):
    cells=[[str(x) for x in row] for row in table]
    assert cells and all(all(c not in s for c in '\n\r\t') for row in cells for s in row)
    p.write_text(''.join('\t'.join(row)+'\n' for row in cells))
def prompt(row,source=False):
    ref=row['source'] if source else '(none provided)'
    assert not source or ref
    return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'
        'Follow the requested answer format. Give only the answer.'
        '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: '+row['case_id']+
        '\nReference: '+ref+'\nQuestion: '+row['question']+
        '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
def runtime(model=False):
    pin=read(OLD/'pinned-runtime.json')
    prior=read(OLD/'runtime.json')
    for name,h in prior['classes'].items():assert sha(OLD/'classes'/name)==h,name
    for name,h in pin['jars'].items():assert sha(Path(name))==h,name
    if model:assert sha(Path(pin['fixed_model']))==pin['checkpoint_sha256']
    return pin
def cp(pin):
    return os.pathsep.join([str(HERE/'classes'),str(OLD/'classes'),*pin['jars']])
def prepare():
    pin=runtime()
    classes=HERE/'classes';classes.mkdir(exist_ok=True)
    subprocess.run([str(Path(pin['java']).with_name('javac')),'--release','25','-cp',cp(pin),'-d',classes,HERE/'Cold34.java'],check=True)
    fake={'case_id':'ABC','question':'Which one?','source':'private fact ABC'}
    assert 'private fact ABC' not in prompt(fake) and 'private fact ABC' in prompt(fake,True)
    own=[HERE/n for n in ('Cold34.java','run.py','verify.py')]+list(sorted(classes.glob('*.class')))
    save(HERE/'pins.json',{p.relative_to(HERE).as_posix():sha(p) for p in own})
def make_jobs(records, out):
    assn=[r for r in records if r['template'] in VIEWS]
    assert len(assn)==8 and len(records)==14
    assert sum(r['template']=='retention' for r in records)==6
    table={(r['template'],r['side']):r for r in assn}
    assert sorted(table)==sorted((template,side) for template in VIEWS for side in 'ab')
    def job(r,src=False):
        return [r['id'],r.get('side') or '',r['template'],b64(prompt(r,src))]
    tsv(out/'student-jobs.tsv',[job(r) for r in records])
    tsv(out/'source-jobs.tsv',[job(r,True) for r in assn])
    paired=[]
    for r in assn:
        rival=table[r['template'],'a' if r['side']=='b' else 'b']
        assert r['question']==rival['question'] and r['case_id']!=rival['case_id']
        assert prompt(r).replace('Document ID: '+r['case_id'],'Document ID: '+rival['case_id'])==prompt(rival)
        paired.append([*job(r),b64(prompt(rival))])
    tsv(out/'teacher-jobs.tsv',paired)
def run(doc):
    if doc.startswith('r'):
        assert read(ROOT/'control/development-gate.json')['release_reserved']
    assert doc in [f'd{i}' for i in range(1,5)]+[f'r{i}' for i in range(1,9)]
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    pin=runtime(model=True)
    for k,h in read(HERE/'pins.json').items():assert sha(HERE/k)==h,k
    fits=ROOT/'runs'/f'{doc}-fit'
    result=read(fits/'complete.json'); snapshots=result['snapshots']
    for name,h in snapshots.items():assert sha(fits/name)==h,name
    phase={}
    def load_head(arm,order,step,rel):
        return (arm,order,step,snapshots[rel],str(fits/rel))
    if result['source_pass']:
        starts={snapshots[f'{a}-{o}/start.bin'] for a in STUDENTS for o in ORDERS}
        assert len(starts)==1
        phase['0']=[load_head('initial','shared',0,'ordinary-AB/start.bin')]
        for step,filename in [(48,'midpoint.bin'),(96,'adapter.bin')]:
            phase[str(step)]=[load_head(a,o,step,f'{a}-{o}/{filename}') for a in STUDENTS for o in ORDERS]
        phase['teacher']=[load_head(a,'shared',96,'preference-BA/adapter.bin') for a in ('teacher1','teacher5')]
    phase['source']=[('source','shared',0,pin['checkpoint_sha256'],'base')]
    runs=ROOT/'runs'/f'{doc}-cold';runs.mkdir(exist_ok=True)
    records=rows(ROOT/'data'/doc/'eval.jsonl')
    make_jobs(records,runs)
    receipts=[]
    for stage,heads in phase.items():
        jobs='teacher' if stage=='teacher' else 'source' if stage=='source' else 'student'
        rdir=runs/'phases'/stage;rdir.mkdir(parents=True,exist_ok=True)
        hp=rdir/'heads.tsv';tsv(hp,heads)
        jp=runs/f'{jobs}-jobs.tsv'
        hp_digest=sha(hp);jp_digest=sha(jp)
        receipt_file=rdir/'receipt.json'
        # Recover interrupted orchestration while preserving every emitted native response.
        if receipt_file.exists():
            prev=read(receipt_file)
            for k,h in prev['files'].items():assert sha(rdir/k)==h
            assert prev['exit']==0 and prev['jobs_sha256']==jp_digest and prev['heads_sha256']==hp_digest
            receipts.append(prev);continue
        out=rdir/f'attempt-{1+len(list(rdir.glob("attempt-*"))):02d}';out.mkdir()
        cmd=[pin['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',cp(pin),'Cold34',pin['fixed_model'],doc,stage,str(hp),str(jp),str(out)]
        t=time.monotonic();start=stamp()
        print(start,doc,'cold',stage,flush=True)
        with (out/'java.log').open('x') as sink:
            proc=subprocess.run(cmd,stdout=sink,stderr=subprocess.STDOUT,pass_fds=(fd,))
        receipt={'doc':doc,'stage':stage,'exit':proc.returncode,'started':start,'ended':stamp(),
                 'seconds':time.monotonic()-t,'argv':cmd,'attempt':out.name,
                 'heads_sha256':hp_digest,'jobs_sha256':jp_digest}
        save(out/'launch.json',receipt)
        if proc.returncode:
            print((out/'java.log').read_text()[-1000:],flush=True)
            proc.check_returncode()
        rc=read(out/'native.json');receipt['pid']=rc['pid']
        assert rc['optimizer_steps']==0 and rc['answers']==len(heads)*(8 if stage in ('teacher','source') else 14)
        receipt['files']={f'{out.name}/{name}':sha(out/name) for name in ['answers.jsonl','positions.jsonl','native.json']}
        receipts.append(receipt)
        save(receipt_file,receipt)
    assert len({r['pid'] for r in receipts})==len(phase)
    for filename in ('answers.jsonl','positions.jsonl'):
        with (runs/filename).open('wb') as sink:
            for r in receipts:
                sink.write((runs/'phases'/r['stage']/r['attempt']/filename).read_bytes())
    for name,h in snapshots.items():assert sha(fits/name)==h,name
    save(runs/'restarts.json',receipts)
    from verify import verify
    summary=verify(runs,doc,result['source_pass'])
    save(runs/'complete.json',{**summary,'exit':0,'source_pass':result['source_pass'],'fit_receipt_sha256':sha(fits/'complete.json'),
         'dataset_sha256':sha(ROOT/'data'/doc/'eval.jsonl'),'snapshots':snapshots})
    print(f"{doc} cold complete: {summary['answers']} answers, {len(phase)} new processes.",flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('prepare')
    r=sub.add_parser('run');r.add_argument('document')
    a=p.parse_args()
    if a.action=='prepare':prepare()
    else:run(a.document)
