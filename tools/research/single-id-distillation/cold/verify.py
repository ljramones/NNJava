"""Verify cold inference receipts, per-token provenance, prompts and forward counts offline."""
from collections import Counter,defaultdict
import argparse
import base64
import hashlib
import json
from pathlib import Path

END={128001,128008,128009}
ASSISTANT='<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
VIEWS=('teaching','listed','listed_rev','no_list')
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l]
def verify(out,doc,ok):
    answers=rows(out/'answers.jsonl');positions=rows(out/'positions.jsonl')
    key=lambda r:(r['arm'],r['order'],r['step'],r['id'])
    receipts=json.loads((out/'restarts.json').read_text())
    assert len(receipts)==(5 if ok else 1) and len({r['pid'] for r in receipts})==len(receipts)
    assert all(r['exit']==0 for r in receipts) and all(a['ended']<=b['started'] for a,b in zip(receipts,receipts[1:]))
    prompts={}
    for t in ('student','teacher','source'):
        for l in (out/f'{t}-jobs.tsv').read_text().splitlines():
            c=l.split('\t');assert len(c)==(5 if t=='teacher' else 4)
            p=base64.b64decode(c[3]).decode()
            assert p.endswith(ASSISTANT) and p.count('Document ID: ')==1
            assert ('\nReference: (none provided)\nQuestion: ' in p)==(t!='source')
            prompts[t,c[0]]=p
    expected={}
    for p in receipts:
        kind=p['stage'];classes='teacher' if kind=='teacher' else 'source' if kind=='source' else 'student'
        for line in (out/'phases'/kind/'heads.tsv').read_text().splitlines():
            arm,order,step,sha,unused_path=line.split('\t')
            for group,id_ in prompts:
                if group==classes:
                    k=(arm,order,int(step),id_);assert k not in expected
                    expected[k]=sha
    assert len(answers)==len(set(key(r) for r in answers))==len(expected)==(150 if ok else 8)
    assert set(key(r) for r in answers)==set(expected)
    ledger=defaultdict(list)
    for p in positions:ledger[key(p)].append(p)
    input_ids={};frozen={};base_repeats=0
    meter=defaultdict(Counter)
    for r in answers:
        k=key(r);arm,order,step,id_=k;ids=r['emitted_ids']
        assert r['doc']==doc and r['head_sha256']==expected[k]
        ps=ledger[k];assert len(ps)==len(ids)==r['target_forwards']
        paired=arm=='teacher5';source=arm=='source'
        assert source==r['source_present'] and r['sessions']==(2 if paired else 1)
        assert r['prefills']==1 and r['decodes']==len(ids)-1 and r['other_prefills']==int(paired) and r['other_decodes']==(len(ids)-1 if paired else 0)
        assert r['other_forwards']==(len(ids) if paired else 0)
        assert (r['stop']=='eog')==(ids[-1] in END) and not any(v in END for v in ids[:-1]) and 1<=len(ids)<=32
        assert r['stop']=='eog' or (r['stop']=='cap' and len(ids)==32)
        identity=(r['source_present'],id_)
        assert input_ids.setdefault(identity,r['prompt_ids'])==r['prompt_ids']
        assert bool(r['other_prompt_ids'])==paired
        for i,pos in enumerate(ps):
            assert pos['pos']==i and pos['token']==ids[i] and pos['target_prefix']==ids[:i]
            assert pos['other_prefix']==(ids[:i] if paired else None)
            assert (pos['sibling_sha256'] is not None)==paired
            if not paired:assert pos['final_sha256']==pos['adapted_sha256']
            if arm in ('source','initial'):assert pos['base_sha256']==pos['adapted_sha256']
            entry=(*identity,tuple(ids[:i]))
            if entry in frozen:base_repeats+=1
            assert frozen.setdefault(entry,pos['base_sha256'])==pos['base_sha256']
        m=meter['/'.join(map(str,(arm,order,step)))]
        for f in ('sessions','prefills','decodes','other_prefills','other_decodes','target_forwards','other_forwards','elapsed_ns'):m[f]+=r[f]
        m['answers']+=1;m['capped']+=(r['stop']=='cap')
    if ok:
        for r in answers:
            if r['arm']=='teacher5':
                peer=next(s for s in answers if s['arm']=='teacher1' and s['template']==r['template'] and s['side']!=r['side'])
                assert peer['prompt_ids']==r['other_prompt_ids'] and r['prompt_ids']!=r['other_prompt_ids']
    assert len(positions)==sum(len(r['emitted_ids']) for r in answers)
    return dict(answers=len(answers),positions=len(positions),cold_jvms=len(receipts),pids=[r['pid'] for r in receipts],
                step_zero_representative='initial/shared/0',source_present_controls=8,identical_repeated_base_prefixes=base_repeats,
                work={k:dict(v) for k,v in sorted(meter.items())},optimizer_steps=0,
                answers_sha256=hashlib.sha256((out/'answers.jsonl').read_bytes()).hexdigest(),
                positions_sha256=hashlib.sha256((out/'positions.jsonl').read_bytes()).hexdigest())
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('dir',type=Path);a=cli.parse_args()
    receipt=json.loads((a.dir/'complete.json').read_text())
    doc=a.dir.name.removesuffix('-cold')
    result=verify(a.dir,doc,receipt['source_pass'])
    assert all(receipt[k]==v for k,v in result.items())
    print(f"{doc}: {result['answers']} answers, {result['positions']} checked positions, {result['cold_jvms']} JVMs")
