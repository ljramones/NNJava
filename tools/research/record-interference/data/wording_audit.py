"""Post-result sensitivity audit of singular versus multiple asserted assignments."""
from collections import Counter
import json
from pathlib import Path
from grade import hits
from score import DATA,rows,save

def main():
    d=DATA/'results/fixed'
    items=rows(d/'items.jsonl')
    keys={(doc,k['id']):k for doc in ('p1','p2','p3','p4') for k in rows(DATA/doc/'eval-keys.jsonl')}
    groups=[]
    for view in ('teach','test'):
        a=[r for r in items if r['task']=='two' and r['view']==view and r['step']==96 and r['pair']!='bell']
        for sched,order in sorted({(r['schedule'],r['order']) for r in a}):
            rs=[r for r in a if (r['schedule'],r['order'])==(sched,order)]
            counts=Counter();capped=[]
            for r in rs:
                t=r['generated'].casefold()
                c=tuple(sum(bool(hits(t,v)) for v in f['choices']) for f in keys[r['pair'],r['id']]['fields'])
                counts[c]+=1
                if not r['natural_eog']:capped.append(r['id'])
            groups.append(dict(view=view,schedule=sched,order=order,answers=len(rs),mentions_both_workers_and_both_objects=counts[2,2],
                             mentions_exactly_one_worker_and_one_object=counts[1,1],natural_end=len(rs)-len(capped),capped=capped))
    save(d/'wording-audit.json',dict(classification='Descriptive lexical mentions, without regrading; multiple-checkpoint observations of four independent documents.',groups=groups))
if __name__=='__main__':main()
