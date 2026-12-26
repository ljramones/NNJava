"""Describe first on-policy rollouts from the fit ledgers. Evaluation metrics use cold models."""
import argparse
import collections
import json
from pathlib import Path
import sys

def compute(root):
    sys.path.insert(0,str(root/'data'))
    from grade import extract
    labels={r['id']:r for r in [json.loads(t) for t in (root/'data/qual/baseline-keys.jsonl').read_text().splitlines()]}
    result={}
    for name in ('fix-short','fix-two'):
        d=root/'runs'/name
        if not (d/'complete.json').exists(): continue
        pos=[json.loads(t) for t in (d/'positions.jsonl').read_text().splitlines()]
        first=collections.defaultdict(list)
        for p in pos:
            if p['rollout']==0:
                first[(p['id'],p['epoch'])].append(p)
        by=collections.defaultdict(list)
        for (i,e),path in first.items():
            key=labels[i]
            vals,offsets=extract(''.join(p['piece'] for p in path),key['fields'])
            good=vals==[f['answer'] for f in key['fields']]
            by[i].append(dict(epoch=e+1,correct=good,assertions=vals,eog=path[-1]['eog']))
        result[name]={}
        subjects=sorted(by)
        assert len(subjects)==2 and len(by[subjects[0]])==len(by[subjects[1]])
        for period,(a,b) in {'first_half':(0,len(by[subjects[0]])//2),'second_half':(len(by[subjects[0]])//2,len(by[subjects[0]]))}.items():
            aa=by[subjects[0]][a:b];bb=by[subjects[1]][a:b]
            result[name][period]={
                'records':{i:{'correct':sum(v['correct'] for v in z),'terminated':sum(v['eog'] for v in z),'rollouts':len(z)} for i,z in zip(subjects,(aa,bb))},
                'both_records_correct_in_intervening_update_schedule':sum(v['correct'] and w['correct'] for v,w in zip(aa,bb)),
                'same_extracted_values':sum(v['assertions']==w['assertions'] for v,w in zip(aa,bb)),
                'both_emitted_other_records_gold':sum(
                    v['assertions']==[f['answer'] for f in labels[subjects[1]]['fields']]
                    and w['assertions']==[f['answer'] for f in labels[subjects[0]]['fields']]
                    for v,w in zip(aa,bb))}
    return dict(fits=result,scope='Descriptive change during alternating teaching: each side is probed before its own update, separated by the other side update. Counted outputs are the first natural rollout per exposure. No frozen midpoint/endpoint is inferred from these interleaved observations.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.write_text(json.dumps(compute(args.root),indent=2)+'\n')
