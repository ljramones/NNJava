"""Describe within-record list-order changes from the already frozen strict and semantic scores."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def main():
    items=rows(ROOT/'score/results/items.jsonl')
    inputs={r['id']:r for r in rows(ROOT/'data/inputs.jsonl')}
    ix={(r['pair'],r['arm'],r['side'],r['template']):r for r in items}
    raw=[];summary={}
    for arm in sorted({r['arm'] for r in items}):
        summary[arm]={}
        for template in ['minimal','independent']:
            counts=Counter()
            doc=[]
            for pair in ['p1','p2','p3','p4']:
                old_objs=[];new_objs=[]
                for side in ['a','b']:
                    a,b=(ix[pair,arm,side,t] for t in [template,template+'_rev'])
                    wa,oa=a['strict_fields'];wb,ob=b['strict_fields']
                    old_objs.append(oa);new_objs.append(ob)
                    both=wa is not None and wb is not None
                    items_known=oa is not None and ob is not None
                    counts['strict_worker_comparable']+=both
                    counts['strict_object_comparable']+=items_known
                    counts['flipped_worker']+=both and wa!=wb
                    counts['flipped_object']+=items_known and oa!=ob
                    counts['correct_to_wrong']+=a['correct'] and not b['correct']
                    counts['wrong_to_correct']+=b['correct'] and not a['correct']
                    raw.append(dict(pair=pair,arm=arm,template=template,side=side,normal_worker=wa,reverse_worker=wb,normal_object=oa,
                            reverse_object=ob,normal_correct=a['correct'],reverse_correct=b['correct']))
                if None not in old_objs+new_objs and len(set(old_objs))==len(set(new_objs))==1 and old_objs!=new_objs:
                    doc.append(pair)
            summary[arm][template]=dict(**counts,both_siblings_flip_together=doc)
    d=ROOT/'audit'
    (d/'list-order.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (d/'list-order.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]),lineterminator='\n');w.writeheader();w.writerows(raw)
if __name__=='__main__':main()
