"""Validate the inference ledgers and match each anchor's full-logit hash to Step 29."""
from collections import defaultdict, Counter
import base64
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
def rows(data):
    return [json.loads(s) for s in data.splitlines() if s]
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def export_history(previous):
    data=ROOT/'data'
    expected=rows((data/'anchor-reference.jsonl').read_text())
    records=[]
    with zipfile.ZipFile(previous) as z:
        for pair in ('p1','p2','p3','p4'):
            original=rows(z.read(f'runs/{pair}-fixed-cold/positions.jsonl'))
            groups=defaultdict(list)
            for row in original:
                if row['step'] not in [0,96]:continue
                name=row['id'].replace('-test','-original')
                arm='parent' if row['step']==0 else row['schedule']+'-'+row['order']
                groups[(name,arm)].append(row)
            for e in expected:
                if not e['id'].startswith(pair+'-'):continue
                vals=groups[e['id'],e['arm']]
                assert len(vals) and [v['token'] for v in vals]==e['emitted_ids']
                records.append(dict(id=e['id'],arm=e['arm'],base=[v['base_sha256'] for v in vals],adapted=[v['student_sha256'] for v in vals]))
    assert len(records)==80
    (ROOT/'audit/historical-logits.jsonl').write_text(''.join(json.dumps(v,separators=(',',':'))+'\n' for v in records))
def check(root):
    inputs={r['id']:r for r in rows((root/'data/inputs.jsonl').read_text())}
    history={(r['id'],r['arm']):r for r in rows((root/'audit/historical-logits.jsonl').read_text())}
    assert len(inputs)==48 and len(history)==80
    prefix_hash={}
    summary={}
    for phase in ('anchors','clear'):
        folder=root/'runs'/phase
        ans=rows((folder/'answers.jsonl').read_text())
        groups=defaultdict(list)
        for row in rows((folder/'positions.jsonl').read_text()):
            groups[row['id'],row['arm']].append(row)
        assert len(ans)==len(groups)==(80 if phase=='anchors' else 208)
        checked=0;counts=Counter()
        for a in ans:
            key=(a['id'],a['arm']); pp=groups[key]
            assert [p['pos'] for p in pp]==list(range(len(pp))) and [p['token'] for p in pp]==a['emitted_ids']
            assert not any(p['eog'] for p in pp[:-1]) and (a['stop']=='eog')==pp[-1]['eog']
            assert 1<=len(pp)<=32 and (len(pp)==32 or a['stop']=='eog')
            counts['teacher' if a['arm']=='teacher' else 'closed']+=1
            for i,r in enumerate(pp):
                k=(a['id'],a['arm']=='teacher',tuple(a['emitted_ids'][:i]))
                if k in prefix_hash:
                    checked+=1
                    assert r['base_sha256']==prefix_hash[k]
                prefix_hash[k]=r['base_sha256']
                if a['arm'] in ('teacher','parent'):
                    assert r['student_sha256']==r['base_sha256']
            if phase=='anchors':
                ref=history[key]
                assert ref['base']==[p['base_sha256'] for p in pp] and ref['adapted']==[p['student_sha256'] for p in pp]
        work=json.loads((folder/'work.json').read_text())
        assert work['optimizer_steps']==0
        for w,key in [('source_teacher','teacher'),('closed_book','closed')]:
            v=work[w]
            assert v['sessions']==v['prefills']==counts[key]
            assert v['emitted_tokens']-v['sessions']==v['decodes']
            assert v['hidden_downloads']==(v['emitted_tokens'] if key=='closed' else 0)
        summary[phase]=dict(cases=len(ans),tokens=sum(len(a['emitted_ids']) for a in ans),counts=dict(counts),repeat_base_checks=checked,work=work)
    return summary
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='export':
        export_history(Path(sys.argv[2]))
    else:
        result=check(ROOT)
        write(ROOT/'audit/native-evidence.json',result)
        print(json.dumps(result))
