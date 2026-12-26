"""Freeze, train and audit all Step 34 teacher and student arms for one authorized document."""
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

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=Path('/private/tmp/nnjava-step31/fit')
sys.path.insert(0,str(ROOT/'score'))
from grade import extract
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(line) for line in p.read_text().splitlines()]
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def runtime():
    pins=read(PRIOR/'pinned-runtime.json');historical=read(PRIOR/'runtime.json')
    for k,v in historical['classes'].items():assert sha(PRIOR/'classes'/k)==v,k
    for k,v in pins['jars'].items():assert sha(Path(k))==v,k
    cp=os.pathsep.join([str(HERE/'classes'),str(PRIOR/'classes'),*pins['jars']])
    return pins,cp
def prepare():
    pins,cp=runtime();classes=HERE/'classes';classes.mkdir(exist_ok=True)
    sources=[HERE/'Distill34.java',HERE/'Check34.java']
    subprocess.run([str(Path(pins['java']).with_name('javac')),'--release','25','-cp',cp,'-d',classes,*sources],check=True)
    checks={x:json.loads(subprocess.check_output([pins['java'],'-cp',cp,x],text=True)) for x in ['Check34','AdapterGradientTest','Gradient31']}
    write(HERE/'checks.json',checks)
    files=[*sources,HERE/'run.py',*sorted(classes.glob('*.class'))]
    write(HERE/'pins.json',dict(native={str(p.relative_to(ROOT)):sha(p) for p in files},runtime_sha256=sha(PRIOR/'runtime.json'),
        checkpoint_sha256=pins['checkpoint_sha256'],prior_teacher_class_sha256=sha(PRIOR/'classes/Fit31$Arm.class'),source_score_sha256=sha(ROOT/'score/grade.py')))
    print('Qualified teacher and student math.',checks['Check34'])
def prompt(r,source):
    ref=r['source'] if source else '(none provided)'
    return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nFollow the requested answer format. Give only the answer.'
            '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: '+r['case_id']+
            '\nReference: '+ref+'\nQuestion: '+r['question']+'<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
def verify(pair,root=None):
    root=root or ROOT;out=root/'runs'/f'{pair}-fit';source=read(out/'source.json')
    if not source['passed']:
        assert not (out/'student-steps.jsonl').exists()
        return dict(source_pass=False,snapshots={},teacher_steps=0,student_steps=0)
    st=rows(out/'states.jsonl');tar=rows(out/'targets.jsonl');updates=rows(out/'student-steps.jsonl');teacher=rows(out/'teacher-steps.jsonl');w=read(out/'work.json')
    assert len(teacher)==96 and [(t['arm'],t['from'],t['to']) for t in teacher]==[('preference-BA',i,i+1) for i in range(96)]
    sides={x['side']:x for x in source['rows']};lens={}
    for side in range(2):
        tokens=sides['ab'[side]]['emitted_ids'];lens[side]=len(tokens)
        seq=[r for r in tar if r['side']==side]
        assert [r['token'] for r in seq]==tokens and [r['position'] for r in seq]==list(range(len(tokens)))
        for i,r in enumerate(seq):
            own=st[r['state']]
            assert own['side']==side and own['prefix']==r['prefix']==tokens[:i] and own['source_top']==tokens[i]
            assert own['base_sha256']==r['own_closed_prompt_sha256'] and own['teacher_sha256']==r['source_logits_sha256']
            for k in ['ordinary_mixture_sha256','fivefold_mixture_sha256','own_teacher_logits_sha256','sibling_teacher_logits_sha256']:
                assert len(bytes.fromhex(r[k]))==32
        assert st[seq[-1]['state']]['eog'] and all(not st[t['state']]['eog'] for t in seq[:-1])
    # Identical source prefix in reciprocal paths must produce the same full logits when roles are swapped.
    byprefix={(r['side'],tuple(r['prefix'])):r for r in tar};cross=0
    for r in tar:
        other=byprefix.get((1-r['side'],tuple(r['prefix'])))
        if other:
            assert r['sibling_teacher_logits_sha256']==other['own_teacher_logits_sha256']
            cross+=1
    assert cross>=2 and len(updates)==384
    expected=48*sum(lens.values())
    for arm in w['students']:
        arr=[r for r in updates if r['arm']==arm];assert len(arr)==96
        for i,r in enumerate(arr):
            side=(i%2)^int(arm.endswith('-BA'))
            assert r['side']==side and r['update']==i+1 and r['positions']==lens[side] and r['objective']>=-1e-7
        assert sum(r['positions'] for r in arr)==expected==w['students'][arm]['positions']==w['students'][arm]['backwards']
    assert w['target_positions']==sum(lens.values()) and w['cached_teacher_head_evaluations']==2*sum(lens.values())
    assert w['teacher_steps']==96 and w['teacher_backward_positions']==sum(r['backwards'] for r in teacher)
    identity={str(p.relative_to(out)):sha(p) for p in sorted(out.glob('*/*.bin'))}
    assert len(identity)==15 and len({identity[f'{a}/start.bin'] for a in w['students']})==1
    assert identity['ordinary-AB/start.bin']!=identity['preference-BA/start.bin']
    return dict(source_pass=True,snapshots=identity,teacher_steps=96,student_steps=384,student_positions_per_arm=expected,source_length_by_side=lens,
                reciprocal_cached_logits_checked=cross)
def run(pair):
    if pair not in [f'd{i}' for i in range(1,5)]+[f'r{i}' for i in range(1,9)]:raise ValueError(pair)
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    pins,cp=runtime();freeze=read(HERE/'pins.json')
    assert sha(PRIOR/'runtime.json')==freeze['runtime_sha256'] and sha(ROOT/'score/grade.py')==freeze['source_score_sha256']
    for k,h in freeze['native'].items():assert sha(ROOT/k)==h,k
    out=ROOT/'runs'/f'{pair}-fit';out.mkdir(parents=True,exist_ok=False)
    fixtures=sorted(rows(ROOT/'data'/pair/'teach.jsonl'),key=lambda r:r['side'])
    assert [r['side'] for r in fixtures]==['a','b'] and all(r['pair']==pair for r in fixtures)
    job=out/'jobs.tsv'
    def enc(x):return base64.b64encode(x.encode()).decode()
    job.write_text(''.join('\t'.join([r['id'],r['side'],*[enc(x) for x in (prompt(r,False),prompt(r,True),r['worker'],r['object'],r['alternative'])]])+'\n' for r in fixtures))
    def phase(name):
        args=[pins['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',cp,'Distill34',name,pins['fixed_model'],str(job),str(out)]
        t=time.monotonic()
        with (out/f'{name}.log').open('x') as f:p=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,))
        if p.returncode: print((out/f'{name}.log').read_text()[-3500:]);p.check_returncode()
        return time.monotonic()-t
    source_seconds=phase('source');scored=[]
    for r,a in zip(fixtures,rows(out/'source-answers.jsonl'),strict=True):
        assert r['side']==a['side'] and r['id']==a['id']
        specs=[dict(role=role,choices=sorted(x.lower() for x in r[k])) for role,k in [('worker','workers'),('item','objects')]]
        fields,_=extract(a['generated'],specs)
        correct=(fields==[r['worker'].lower(),r['object'].lower()] and a['stop']=='eog')
        scored.append(dict(**a,extracted=fields,correct=correct))
    passed=all(r['correct'] for r in scored)
    write(out/'source.json',dict(passed=passed,rows=scored,seconds=source_seconds))
    fit_seconds=0
    if passed:
        (out/'approved-source-ids.txt').write_text(''.join(','.join(map(str,r['emitted_ids']))+'\n' for r in scored))
        fit_seconds=phase('fit')
    results=verify(pair)
    write(out/'complete.json',dict(pair=pair,exit=0,source_seconds=source_seconds,fit_seconds=fit_seconds,**results))
    print(pair,passed,source_seconds,fit_seconds,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','verify']);parser.add_argument('pair',nargs='?')
    a=parser.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='verify':print(verify(a.pair))
    else:run(a.pair)
