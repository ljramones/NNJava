"""Descriptive readout of both halves of swaps. Run after blind extraction and scoring."""
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path

def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

def score(root):
    rows=lines(root/'item-scores.jsonl')
    pair=defaultdict(list)
    for r in rows:
        if r['panel']=='retention':continue
        pair[r['arm'],r['panel'],r['document_pair'],r['task'],r['wording']].append(r)
    acc=defaultdict(Counter)
    for (arm,panel,doc,task,word),v in pair.items():
        assert len(v)==2
        n=sum(i['correct'] for i in v)
        c=acc[arm,panel];c['total_pairs']+=1;c[['neither_side_correct','one_side_correct','both_sides_correct'][n]]+=1
        changed=[j for j,(x,y) in enumerate(zip(v[0]['gold'],v[1]['gold'])) if x!=y]
        assert changed
        def observed(r):return tuple(r['assertions'][j] for j in changed)
        old,new=map(observed,v)
        if None in old+new:
            c['missing_or_ambiguous_changed_field_on_at_least_one_side']+=1
        elif old==new:
            c['same_recognized_answer_on_changed_field']+=1
        else:
            c['different_recognized_answers_on_changed_field']+=1
    out={a:{p:dict(acc[a,p]) for p in ('reserved','late')} for a in sorted({r['arm'] for r in rows})}
    (root/'swap-diagnostics.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':
    score(Path(sys.argv[1]))
