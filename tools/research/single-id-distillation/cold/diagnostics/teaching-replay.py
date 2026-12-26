"""At matched free prefixes, check that teacher/parent/source logits reproduce the distillation capture."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def analyze(stage):
    documents=[f'd{i}' for i in range(1,5)] if stage=='development' else [f'r{i}' for i in range(1,9)]
    comparisons=[];summary={}
    for doc in documents:
        fit=ROOT/'runs'/f'{doc}-fit';cold=ROOT/'runs'/f'{doc}-cold'
        s=json.loads((fit/'source.json').read_text())
        if not s['passed']:continue
        targets={(r['side'],tuple(r['prefix'])):r for r in rows(fit/'targets.jsonl')}
        positions=[r for r in rows(cold/'positions.jsonl') if r['template']=='teaching' and r['arm'] in ('source','teacher1','teacher5','initial')]
        count=Counter()
        for r in positions:
            key=(int(r['side']=='b'),tuple(r['target_prefix']))
            t=targets.get(key)
            if t is None:continue
            arm=r['arm'];expected={
              'initial':t['own_closed_prompt_sha256'], 'source':t['source_logits_sha256'],
              'teacher1':t['own_teacher_logits_sha256'], 'teacher5':t['gain5_logits_sha256']}[arm]
            assert expected==r['final_sha256'],(doc,arm,key)
            if arm=='teacher5':
                assert t['own_teacher_logits_sha256']==r['adapted_sha256']
                assert t['sibling_teacher_logits_sha256']==r['sibling_sha256']
            if arm in ('teacher1','teacher5','initial'):
                assert t['own_closed_prompt_sha256']==r['base_sha256']
            assert arm=='initial' or r['token']==t[{'teacher1':'ordinary_top','teacher5':'fivefold_top','source':'source_top'}[arm]]
            count[arm]+=1
            comparisons.append(dict(doc=doc,arm=arm,id=r['id'],position=r['pos'],chosen=r['token'],target=t['token'],
             correct_next=(r['token']==t['token']),vocab_sha256=expected))
        assert count['source']==len(targets)
        summary[doc]=dict(count)
    out=HERE/stage;out.mkdir(exist_ok=True)
    (out/'teaching-prefix-replay.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    with (out/'teaching-prefix-replay.csv').open('w',newline='') as f:
        if comparisons:
            w=csv.DictWriter(f,fieldnames=comparisons[0],lineterminator='\n');w.writeheader();w.writerows(comparisons)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','reserved']);args=p.parse_args();analyze(args.stage)
