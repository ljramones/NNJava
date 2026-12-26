"""Recompute document-specific evidence directly from emitted text using the prior strict extractor."""
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PHRASINGS=('teach','original','minimal','minimal_rev','independent','independent_rev')
ARMS=('parent','alternating-AB','alternating-BA','joint-AB','joint-BA','teacher')
DOCS=('p1','p2','p3','p4')
def rows(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def analyze():
    grade=ROOT/'score/grade.py'
    assert hashlib.sha256(grade.read_bytes()).hexdigest()==next(line.split()[0] for line in (ROOT/'score/SHA256SUMS').read_text().splitlines() if line.split()[-1].split('/')[-1]=='grade.py')
    modspec=importlib.util.spec_from_file_location('frozen_step29',grade);mod=importlib.util.module_from_spec(modspec);modspec.loader.exec_module(mod)
    keys={r['id']:r for r in rows(ROOT/'data/keys.jsonl')}
    answers=rows(ROOT/'runs/anchors/answers.jsonl')+rows(ROOT/'runs/clear/answers.jsonl')
    by_key={(r['id'],r['arm']):r for r in answers}
    assert len(by_key)==len(answers)==len(keys)*len(ARMS)==288
    traces=defaultdict(dict)
    for (key_id,arm),r in by_key.items():
        spec=keys[key_id];p=spec['pair']; t=spec['template']
        role_spec=[{'role':f['role'],'choices':sorted(f['choices'])} for f in spec['fields']]
        got,_=mod.extract(r['generated'],role_spec)
        gold=[f['answer'] for f in spec['fields']]
        traces[arm,t,p][spec['side']]=dict(correct=got==gold,worker=got[0],item=got[1])
    pass_set={}
    by_arm={}
    for arm in ARMS:
        summary={}
        for t in PHRASINGS:
            cases={p:traces[arm,t,p] for p in DOCS}
            assert all(set(v)=={'a','b'} for v in cases.values())
            pp={p for p,v in cases.items() if v['a']['correct'] and v['b']['correct']}
            pass_set[arm,t]=pp
            summary[t]=dict(complete_docs=sorted(pp),
                            individual_assignments_correct=sum(sum(v[s]['correct'] for s in 'ab') for v in cases.values()),
                            unique_object_same=sorted(p for p,v in cases.items() if v['a']['item'] and v['a']['item']==v['b']['item']))
        by_arm[arm]=summary
    comparisons={}
    for arm in ARMS[1:-1]:
        transitions={}
        for t in PHRASINGS[2:]:
            now=pass_set[arm,t];parent=pass_set['parent',t];orig=pass_set[arm,'original']
            transitions[t]=dict(rescued=sorted(now-orig),lost=sorted(orig-now),correct_arm_only=sorted(now-parent),correct_parent_only=sorted(parent-now),correct_both=sorted(now&parent))
        dom={}
        for p in DOCS:
            clear=PHRASINGS[2:]
            arcells=[t for t in clear if p in pass_set[arm,t]]
            pacells=[t for t in clear if p in pass_set['parent',t]]
            orig=p in pass_set[arm,'original']
            advantage=[t for t in arcells if t not in pacells]
            dom[p]=dict(clear_pass=arcells,parent_clear_pass=pacells,advantage=advantage,
                        original_pass=orig,both_forward_questions=all(t in arcells for t in ('minimal','independent')),
                        both_reversed_questions=all(t in arcells for t in ('minimal_rev','independent_rev')),
                        minimal_both_orders=all(t in arcells for t in ('minimal','minimal_rev')),
                        independent_both_orders=all(t in arcells for t in ('independent','independent_rev')),
                        robust_recovery=not orig and len(advantage)==4)
        reversal={}
        for form in ('minimal','independent'):
            flipped=[]; unchanged=[]; unclear=[]
            for doc in DOCS:
                for side in 'ab':
                    normal=traces[arm,form,doc][side]['item']
                    reverse=traces[arm,form+'_rev',doc][side]['item']
                    if normal is None or reverse is None:
                        unclear.append(doc+'-'+side)
                    elif normal==reverse:
                        unchanged.append(doc+'-'+side)
                    else:
                        flipped.append(doc+'-'+side)
            reversal[form]=dict(changed=flipped,unchanged=unchanged,unclear=unclear)
        comparisons[arm]=dict(changes=transitions,documents=dom,
                              object_choice_upon_list_reversal=reversal)
    return dict(documents=4,arms=by_arm,comparisons=comparisons,
                robust_primary=[p for p,v in comparisons['joint-BA']['documents'].items() if v['robust_recovery']])
if __name__=='__main__':
    p=ROOT/'audit/paired-audit.json'
    p.write_text(json.dumps(analyze(),indent=2,sort_keys=True)+'\n')
