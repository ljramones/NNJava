"""Run Step 31's cold checks as a fresh process on the qualified NNJava runtime."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARMS = ('kl', 'preference')
ORDERS = ('AB', 'BA')
SOURCES = ('Adapter.java', 'Step28.java', 'Evaluate31.java')
def check(condition, message):
    if not condition:
        raise ValueError(message)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
def read(path):
    return json.loads(path.read_text())
def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def lines(path,objects):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in objects))
def utc():
    return datetime.now(timezone.utc).isoformat()
def verify_pins(pin):
    check(sha(pin['fixed_model'])==pin['checkpoint_sha256'],'Base checkpoint hash')
    for name,h in pin['jars'].items():
        check(sha(name)==h,'Runtime dependency '+name)
def prompt(row,teacher=False):
    ref=row['source'] if teacher else '(none provided)'
    check(not teacher or ref,'Source missing')
    return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'
        'Follow the requested answer format. Give only the answer.'
        '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: '+row['case_id']+
        '\nReference: '+ref+'\nQuestion: '+row['question']+
        '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
def prepare():
    pin=read(HERE/'pinned-runtime.json')
    verify_pins(pin)
    classes=HERE/'classes';classes.mkdir(exist_ok=True)
    java=Path(pin['java'])
    subprocess.run([str(java.with_name('javac')),'--release','25','-cp',os.pathsep.join(pin['jars']),
                    '-d',str(classes),*[str(HERE/p) for p in SOURCES]],check=True)
    jdk=subprocess.check_output([java,'-version'],text=True,stderr=subprocess.STDOUT)
    check(jdk.strip()==pin['java_version'].strip(),'JVM differs')
    tests=subprocess.check_output([java,'-cp',os.pathsep.join([str(classes),*pin['jars']]),'Step28','test'],text=True)
    fake={'case_id':'ID','question':'Question?','source':'Unique secret.'}
    check('Unique secret.' not in prompt(fake) and 'Unique secret.' in prompt(fake,True),'Source leak')
    meta=dict(utc=utc(),base=pin['checkpoint_sha256'],jdk=jdk,jars=pin['jars'],sources={s:sha(HERE/s) for s in SOURCES},
              classes={p.name:sha(p) for p in sorted(classes.glob('*.class'))},tests=tests.strip(),
              prefill='PACKED',cap=32,vocab=128256,precision='FP16 weights/activations within frozen NNJava model, FP32 low-rank output mapping over expanded normalized hidden activations')
    save(HERE/'runtime.json',meta);print(tests.strip())
def heads_for(fits):
    heads={('parent','common',0):fits/'kl-AB/start.bin'};starts=[]
    for arm in ARMS:
        for order in ORDERS:
            d=fits/f'{arm}-{order}'
            starts.append(sha(d/'start.bin'))
            heads[arm,order,48]=d/'midpoint.bin'
            heads[arm,order,96]=d/'adapter.bin'
    check(len(set(starts))==1,'Initial adapter differs between runs')
    budget=[]
    if (fits/'budget.jsonl').is_file():
        for b in rows(fits/'budget.jsonl'):
            if not b['needed']:
                continue
            order=b['order'];check(order in ORDERS,'Unknown budget order')
            for arm in ARMS:
                step=b[arm+'_step']
                p=fits/f'{arm}-{order}'/'budget.bin'
                key=(arm,order,step) if step>0 else ('parent','common',0)
                if key in heads:
                    check(sha(p)==sha(heads[key]),'Same step budget snapshot differs')
                else:
                    heads[key]=p
                budget.append(dict(arm=arm,order=order,step=step,common_ns=b['common_ns'],path=str(p),sha256=sha(p)))
    return heads,budget
def b64(x):
    return base64.b64encode(x.encode()).decode()
def tsv(path,table):
    records=[[str(x) for x in r] for r in table]
    check(all(all(c not in x for c in ('\t','\n','\r')) for r in records for x in r),'Invalid TSV')
    path.write_text(''.join('\t'.join(r)+'\n' for r in records))
def write_jobs(out,records,heads,paths):
    check(len(records)==18 and len({r['id'] for r in records})==18,'Expected 18 unique questions')
    counts=Counter(r['template'] for r in records)
    for t in ('teaching','clear1','clear1_rev','clear2','clear2_rev','no_list'):
        check(counts[t]==2,'Missing pair '+t)
    check(counts['retention']==6,'Missing retention')
    tsv(out/'heads.tsv',[(*k,v) for k,v in heads.items()])
    plain=[];forced=[]
    for key in [*heads,('teacher','common',0)]:
        teacher=key[0]=='teacher'
        arm='teacher' if teacher else '/'.join(map(str,key))
        for r in records:
            if teacher and r['template']=='retention':
                continue
            p=prompt(r,teacher)
            if r['template']!='retention':
                check((r['source'] in p)==teacher,'Source leakage '+r['id'])
            plain.append((r['id'],arm,b64(p)))
    for r in records:
        if r['template']=='retention':
            continue
        path=paths[r['side']]
        check(path['closing']=='.','Wrong closing')
        predicted=[','.join(map(str,path[k])) for k in ('prefix_ids','correct_ids','alternative_ids')]
        forced.append((r['id'],b64(prompt(r)),b64(path['prefix']),b64(path['correct']),b64(path['alternative']),*predicted))
    tsv(out/'jobs.tsv',plain);tsv(out/'forced-jobs.tsv',forced)
    return plain,forced
def divide_by_budget(out,budget):
    # Keep the primary ledgers fixed in size; duplicate only references to already
    # observed starts or 48/96 endpoints when these are also measured-budget controls.
    for name in ['answers','margins','positions']:
        path=out/(name+'.jsonl'); full=rows(path)
        primary=[v for v in full if v['step'] in (0,48,96)]
        if len(primary)!=len(full):
            lines(path,primary)
        selected=[]
        for b in budget:
            key=(b['arm'],b['order'],b['step']) if b['step'] else ('parent','common',0)
            for v in full:
                if (v['arm'],v['order'],v['step'])==key:
                    selected.append(dict(v,arm=b['arm'],order=b['order'],step=b['step'],source_arm=key[0],source_order=key[1]))
        if selected:
            lines(out/('budget-'+name+'.jsonl'),selected)
def verify(out,records,heads):
    answers=rows(out/'answers.jsonl'); marg=rows(out/'margins.jsonl'); pos=rows(out/'positions.jsonl')
    expected=set()
    for h in [*heads,('teacher','common',0)]:
        for r in records:
            if not(h[0]=='teacher' and r['template']=='retention'):
                expected.add((*h,r['id']))
    key=lambda r:(r['arm'],r['order'],r['step'],r['id'])
    check(len(answers)==len(expected) and {key(r) for r in answers}==expected,'Answer coverage')
    ps=defaultdict(list)
    for p in pos:ps[key(p)].append(p)
    work=read(out/'work.json')
    check(work['optimizer_steps']==0,'Cold process trained')
    prefix_hash={}
    repeats=0
    for a in answers:
        seq=ps[key(a)]
        check([r['token'] for r in seq]==a['emitted_ids'] and [r['pos'] for r in seq]==list(range(len(seq))),'Position order')
        check(1<=len(seq)<=32 and (a['stop']=='eog')==seq[-1]['eog'] and (len(seq)==32 or seq[-1]['eog']) and not any(r['eog'] for r in seq[:-1]), 'Response cap')
        for i,p in enumerate(seq):
            k=(a['id'],a['arm']=='teacher',tuple(a['emitted_ids'][:i]))
            if k in prefix_hash:
                check(prefix_hash[k]==p['base_sha256'],'Frozen base mismatch')
                repeats+=1
            prefix_hash[k]=p['base_sha256']
            if a['arm'] in ('teacher','parent'):
                check(p['student_sha256']==p['base_sha256'],'Frozen baseline mismatch')
    for teacher,seqname in [(False,'closed_book'),(True,'source_teacher')]:
        selected=[a for a in answers if (a['arm']=='teacher')==teacher]
        count=sum(len(a['emitted_ids']) for a in selected)
        w=work[seqname]
        check(w['sessions']==w['prefills']==len(selected) and w['decodes']==count-len(selected),'Forward count')
        check(w['emitted_tokens']==count and w['hidden_downloads']==(0 if teacher else count),'Readback count')
    assignment={r['id'] for r in records if r['template']!='retention'}
    datasets={(*h,i) for h in heads for i in assignment}
    check(len(marg)==len(datasets) and {key(r) for r in marg}==datasets,'Missing forced scores')
    words={x['id']:x for x in rows(out/'tokenization.jsonl')}
    for m in marg:
        for k in ('correct','alternative'):
            a=m[k+'_token_logp']
            check(len(a)==len(words[m['id']][k+'_ids']) and abs(sum(a)-m['full_'+k])<1e-10 and a[0]==m['first_'+k],'Inconsistent conditional probabilities')
        check(abs(m['full_correct']-m['full_alternative']-m['margin'])<1e-10,'Bad full margin')
    charged=sum(len(m['correct_token_logp'])+len(m['alternative_token_logp']) for m in marg)
    check(work['forced']['scored_candidate_tokens']==charged and work['forced']['adapted_heads']==charged,'Forced heads not charged')
    check(work['forced']['sessions']==2*len(assignment),'Missing frozen branches')
    return dict(total_native_generations=len(answers),unique_forced_prompt_checkpoints=len(marg),
                stop=dict(Counter(a['stop'] for a in answers)),repeated_frozen_base_checks=repeats,physical_work=work)
def run(a):
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    check(os.path.samestat(os.fstat(fd),lock.stat()),'Unexpected GPU lock')
    fits=a.fits.resolve(); out=a.out.resolve()
    records=rows(ROOT/'data'/a.pair/'eval.jsonl')
    pin=read(HERE/'pinned-runtime.json'); runtime=read(HERE/'runtime.json')
    verify_pins(pin)
    for p,h in runtime['classes'].items():check(sha(HERE/'classes'/p)==h,p)
    for p,h in runtime['sources'].items():check(sha(HERE/p)==h,p)
    meta=read(fits/'complete.json')
    heads,budget=heads_for(fits)
    hashes={str(path):sha(path) for path in heads.values()}
    out.mkdir(exist_ok=True,parents=True)
    check(not any(out.iterdir()),'Cold output already exists')
    paths={r['side']:r for r in rows(fits/'paths.jsonl')}
    check(set(paths)=={'a','b'},'Two fit paths required')
    jobs,forced=write_jobs(out,records,heads,paths)
    save(out/'budget-selection.json',budget)
    cp=os.pathsep.join([str(HERE/'classes'),*pin['jars']])
    argv=[pin['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',cp,'Evaluate31',pin['fixed_model'],
          str(out/'heads.tsv'),str(out/'jobs.tsv'),str(out/'forced-jobs.tsv'),str(out)]
    save(out/'command.json',dict(utc=utc(),argv=argv,study_pair=a.pair,checkpoint_sha256=hashes,eval_sha256=sha(ROOT/'data'/a.pair/'eval.jsonl'),
        runtime_sha256=sha(HERE/'runtime.json'),fit_sha256=sha(fits/'complete.json'),jobs_sha256=sha(out/'jobs.tsv'),
        forced_jobs_sha256=sha(out/'forced-jobs.tsv')))
    begin=time.monotonic()
    with (out/'java.log').open('x') as log:
        result=subprocess.run(['/usr/bin/time','-l',*argv],stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
    elapsed=time.monotonic()-begin
    if result.returncode:
        save(out/'failure.json',dict(exit=result.returncode,elapsed_seconds=elapsed))
        raise RuntimeError((out/'java.log').read_text()[-2000:])
    new_pid=read(out/'process.json')['pid']
    fit_pid=read(fits/'process.json')['pid'] if (fits/'process.json').exists() else meta['pid']
    check(new_pid!=fit_pid,'Cold evaluation not restarted')
    stats=verify(out,records,heads)
    for path,h in hashes.items():check(sha(path)==h,'Changed checkpoint '+path)
    divide_by_budget(out,budget)
    check(len(rows(out/'answers.jsonl'))==174 and len(rows(out/'margins.jsonl'))==108,'Primary denominator changed')
    peaks={}
    for line in (out/'java.log').read_text().splitlines():
        for name in ['maximum resident set size','peak memory footprint']:
            if line.strip().endswith(name):peaks[name]=int(line.strip().split()[0])
    save(out/'complete.json', dict(**stats,exit=0,elapsed_seconds=elapsed,pid=new_pid,fit_pid=fit_pid,utc=utc(),peak_bytes=peaks,
        primary_free_generations=174,primary_closed=162,source_controls=12,primary_margins=108,budget_arms=budget,
        answers_sha256=sha(out/'answers.jsonl'),margins_sha256=sha(out/'margins.jsonl')))
    print(f'Completed {a.pair} cold: {len(jobs)} generations, {len(forced)} object forks, {elapsed:.1f} s',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='op',required=True)
    sub.add_parser('prepare');r=sub.add_parser('run');r.add_argument('pair')
    r.add_argument('--fits',required=True,type=Path);r.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if a.op=='prepare':prepare()
    else:run(a)
