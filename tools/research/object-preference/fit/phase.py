"""Compile and execute the frozen Step 31 fit under the inherited M4 lock."""
import argparse
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SRC=['Fit31.java','Gradient31.java','Adapter.java','AdapterGradientTest.java','Group29.java','Step28.java']
ARMS=['kl-AB','preference-AB','kl-BA','preference-BA']
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(1<<20),b''):h.update(v)
    return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def utc():return datetime.now(timezone.utc).isoformat()
def prepare():
    pin=read(HERE/'pinned-runtime.json')
    assert sha(pin['fixed_model'])==pin['checkpoint_sha256']
    for path,digest in pin['jars'].items():assert sha(path)==digest
    classes=HERE/'classes';classes.mkdir(exist_ok=True)
    cp=os.pathsep.join([str(classes),*pin['jars']])
    subprocess.run([str(Path(pin['java']).with_name('javac')),'--release','25','-cp',cp,'-d',str(classes),*[str(HERE/f) for f in SRC]],check=True)
    checks={}
    for test in ['Gradient31','AdapterGradientTest']:
        checks[test]=json.loads(subprocess.check_output([pin['java'],'-cp',cp,test],text=True))
    save(HERE/'gradient-check.json',checks)
    save(HERE/'runtime.json',dict(java=pin['java'],checks=checks,source_hashes={k:sha(HERE/k) for k in SRC},classes={p.name:sha(p) for p in sorted(classes.glob('*.class'))},pins=sha(HERE/'pinned-runtime.json')))
    print(checks,flush=True)
def prompt(r,source):
    return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nFollow the requested answer format. Give only the answer.'+
            '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: '+r['case_id']+
            '\nReference: '+(r['source'] if source else '(none provided)')+'\nQuestion: '+r['question']+
            '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
def verify(out):
    work=read(out/'work.json')
    by={(r['arm'],r['from']):r for r in rows(out/'steps.jsonl')}
    assert len(by)==384
    paths=rows(out/'paths.jsonl');capture={r['index']:r for r in rows(out/'states.jsonl')}
    assert len(paths)==2
    budgets=rows(out/'budget.jsonl')
    for side,path in enumerate(paths):
        for tag,key in [('correct_ids','correct_token'),('alternative_ids','alternative_token')]:
            seq=path[tag];prefix=path['prefix_ids'].copy();found=[]
            for t in seq:
                match=[b for b in path['branch_nodes'] if capture[b['state']]['prefix']==prefix and b[key]==t]
                assert len(match)==1
                found.append(match[0]['state']);prefix=prefix+[t]
            assert len(set(found))==len(seq)
    for arm in ARMS:
        label,order=arm.split('-');first=int(order=='BA')
        coverage=Counter();positions=0
        for k in range(96):
            row=by[arm,k]; assert row['to']==k+1
            n=0
            for side,path in enumerate(paths):
                entry=row['ab'[side]]
                ss=[ix for i,ix in enumerate(path['shared_state_ids']) if (i%2)==((k%2)^side^first)]
                fac=[b['state'] for b in path['branch_nodes']]
                assert len(ss)==entry['shared_positions'] and len(fac)==entry['factual_unique_prefixes']
                assert set(ss).isdisjoint(fac)
                coverage.update(ss+fac)
                n+=len(ss)+len(fac)
                assert abs(entry['correct_logp']-entry['alternative_logp']-entry['margin'])<1e-9
            assert n==row['heads']==row['backwards']
            opposite=('preference' if label=='kl' else 'kl')+'-'+order
            assert n==by[opposite,k]['backwards']
            positions+=n
        assert positions==work['arms'][arm]['heads']==work['arms'][arm]['backwards']
        for path in paths:
            assert all(coverage[b['state']]==96 for b in path['branch_nodes'])
            assert all(coverage[ix]==48 for ix in path['shared_state_ids'])
        for name in ['start','midpoint','adapter']:
            assert (out/arm/(name+'.bin')).stat().st_size==4235284
    assert len({sha(out/v/'start.bin') for v in ARMS})==1
    assert sha(out/ARMS[0]/'start.bin')=='2dd5cf1297966e9a92bc195042e59b6d98776250718dea61476e8f8290f20778'
    return dict(snapshots={str(p.relative_to(out)):sha(p) for p in sorted(out.glob('*/*.bin'))},steps=384,positions=sum(r['heads'] for r in by.values()),budget=budgets,gate=read(out/'gate.json'))
def run(pair,out):
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    pin=read(HERE/'pinned-runtime.json');runtime=read(HERE/'runtime.json')
    for name,h in runtime['source_hashes'].items():assert sha(HERE/name)==h
    for name,h in runtime['classes'].items():assert sha(HERE/'classes'/name)==h
    out.mkdir(exist_ok=True,parents=True)
    assert not any(out.iterdir())
    inp=ROOT/'data'/pair/'teach.jsonl'
    rec=sorted(rows(inp),key=lambda r:r['side'])
    assert [r['side'] for r in rec]==['a','b']
    def b(s):return base64.b64encode(s.encode()).decode()
    with (out/'jobs.tsv').open('x') as f:
        for r in rec:
            cols=[r['id'],r['side'],*[b(s) for s in [prompt(r,False),prompt(r,True),r['worker'],r['object'],r['alternative']]]]
            f.write('\t'.join(cols)+'\n')
    args=[pin['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',os.pathsep.join([str(HERE/'classes'),*pin['jars']]),'Fit31',pin['fixed_model'],str(out/'jobs.tsv'),str(out)]
    t=time.monotonic();save(out/'command.json',dict(argv=args,started=utc(),pair=pair,input_sha256=sha(inp),runtime_sha256=sha(HERE/'runtime.json'),jobs_sha256=sha(out/'jobs.tsv')))
    with (out/'java.log').open('x') as f:
        p=subprocess.run(['/usr/bin/time','-l',*args],stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,))
    elapsed=time.monotonic()-t
    if p.returncode!=0:
        print((out/'java.log').read_text()[-1600:]);raise SystemExit(p.returncode)
    checked=verify(out);peaks={}
    for line in (out/'java.log').read_text().splitlines():
        for label in ['maximum resident set size','peak memory footprint']:
            if line.strip().endswith(label):peaks[label]=int(line.strip().split()[0])
    save(out/'complete.json',dict(exit=0,utc=utc(),elapsed_seconds=elapsed,peak_bytes=peaks,**checked))
    print('Fit',pair,'complete',elapsed,checked['gate'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True);sub.add_parser('prepare')
    r=sub.add_parser('run');r.add_argument('pair');r.add_argument('--out',required=True,type=Path)
    v=sub.add_parser('verify');v.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='verify':print(verify(a.out))
    else:run(a.pair,a.out.resolve())
