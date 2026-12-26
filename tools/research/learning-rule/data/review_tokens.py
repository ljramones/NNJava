"""Independently attribute loss terms on the frozen diagnostic teacher trajectory by lexical field."""
import collections
import json
from pathlib import Path
from grade import rows,save
ROOT=Path(__file__).resolve().parent
def analyze(runs):
    sel=json.loads((ROOT/'selected/selection.json').read_text())['short']['chosen']
    k=next(k for k in rows(ROOT/'qual/teach-keys.jsonl') if k['id']==sel['target'])
    gold=k['fields'][0]['answer']
    teacher=[r for r in rows(runs/'qual-source/positions.jsonl') if r['id']==sel['target']]
    summary={}
    for name in ('diag-coverage','diag-early'):
        d=runs/name
        counts=collections.defaultdict(lambda:collections.Counter())
        sampled=rows(d/'positions.jsonl')
        weights=sorted(sampled[0])
        for s in sampled:
            assert s['token']==teacher[s['pos']]['token']
            weight=s.get('multiplicity',s.get('loss_weight',s.get('loss_terms')))
            if weight is None:raise KeyError(weights)
            counts[s['pos']]['forward_positions']+=1
            counts[s['pos']]['loss_terms']+=weight
        cs=[]
        for t in teacher:
            role='termination' if t['eog'] else ('material' if t['piece'].strip().casefold() in gold and t['piece'].strip() else 'ordinary')
            cs.append(dict(position=t['pos'],piece=t['piece'],id=t['token'],role=role,**counts[t['pos']]))
        summary[name]=cs
    return summary
if __name__=='__main__':
    import sys
    save(Path(sys.argv[1]),analyze(ROOT.parent/'runs'))
