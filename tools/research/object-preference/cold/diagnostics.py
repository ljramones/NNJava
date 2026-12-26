"""Audit cold full-object probabilities against the fitting JVM and classify the first failing readout."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
VIEWS=('teaching','clear1','clear1_rev','clear2','clear2_rev','no_list')
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s]
def save(p,data):p.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
def read(p):return json.loads(p.read_text())
def run(root):
    finals=[];audit={}
    for d in sorted((root/'runs').glob('*-cold')):
        if not (d/'complete.json').is_file():continue
        pair=d.name.removesuffix('-cold');fit=root/'runs'/f'{pair}-fit'
        keys={r['id']:r for r in rows(root/'data'/pair/'eval-keys.jsonl')}
        forced={(r['arm'],r['order'],r['step'],keys[r['id']]['template'],keys[r['id']]['side']):r for r in rows(d/'margins.jsonl')}
        tok={r['id']:r for r in rows(d/'tokenization.jsonl')}
        fits=rows(fit/'diagnostics.jsonl')
        seen=set();maxdiff=0
        for f in fits:
            arm,order=f['arm'].split('-')
            for side in ('a','b'):
                key=(arm,order,f['step'],'teaching',side) if f['step'] else ('parent','common',0,'teaching',side)
                m=forced[key]
                for a,b in [('full_correct','correct_logp'),('full_alternative','alternative_logp'),('first_correct','correct_first_logp'),('first_alternative','alternative_first_logp'),('margin','margin'),('first_margin','first_margin')]:
                    diff=abs(m[a]-f[side][b])
                    maxdiff=max(diff,maxdiff)
                    assert diff<5e-8,(pair,key,a,diff)
                    seen.add((key,a))
        fit_states=rows(fit/'states.jsonl')
        for side_idx,side in enumerate('ab'):
            r=forced['parent','common',0,'teaching',side]
            meta=tok[r['id']]
            state=next(v for v in fit_states if v['side']==side_idx and v['prefix']==meta['prefix_ids'])
            assert meta['first_base_sha256']==state['base_sha256'] and meta['first_hidden_sha256']==state['hidden_sha256']
        audit[pair]=dict(cold_comparisons=len(seen),max_absolute_error=maxdiff,frozen_fork_hashes=4)
        sys.path.insert(0,str(root/'score'));from grade import extract
        for_arms=[('parent','common',0)]+[(a,o,s) for a in ('kl','preference') for o in ('AB','BA') for s in (48,96)]
        answers={(r['arm'],r['order'],r['step'],r['id']):r for r in rows(d/'answers.jsonl')}
        for arm,order,step in for_arms:
            for view in VIEWS:
                result={'pair':pair,'arm':arm,'order':order,'step':step,'template':view}
                wins=[];opens=[]
                for side in ['a','b']:
                    m=forced[arm,order,step,view,side];baseline=forced['kl',order,step,view,side] if arm=='preference' else forced['parent','common',0,view,side]
                    k=keys[m['id']]
                    free=answers[arm,order,step,m['id']]
                    fields=[{'role':f['role'],'choices':sorted(f['choices'])} for f in k['fields']]
                    vals,_=extract(free['generated'],fields);gold=[f['answer'] for f in k['fields']]
                    result[side]=dict(full_correct=m['full_correct'],full_alternative=m['full_alternative'],margin=m['margin'],
                        first_correct=m['first_correct'],first_alternative=m['first_alternative'],first_margin=m['first_margin'],
                        correct_probability=math.exp(m['full_correct']),alternative_probability=math.exp(m['full_alternative']),
                        delta_full_correct_logp=m['full_correct']-baseline['full_correct'],delta_full_alternative_logp=m['full_alternative']-baseline['full_alternative'],
                        delta_margin=m['margin']-baseline['margin'],delta_baseline='kl' if arm=='preference' else 'parent',
                        free_strict_candidate_fields_correct=vals==gold,free_answer=free['generated'])
                    wins.append(m['margin']>0);opens.append(vals==gold)
                result['both_forced_full_preferred']=all(wins)
                result['both_free_known_fields_correct']=all(opens)
                result['first_issue']='forced-prefix' if not all(wins) else ('free-generation' if not all(opens) else 'none')
                finals.append(result)
    assert audit
    dest=root/'cold';save(dest/'cross-jvm.json',audit)
    # Atomic single-document facts are the independent units. No aggregate significance test here.
    (dest/'diagnostic-curves.jsonl').write_text(''.join(json.dumps(z,separators=(',',':'))+'\n' for z in finals))
    print(json.dumps(audit))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=ROOT)
    run(a.parse_args().root)
