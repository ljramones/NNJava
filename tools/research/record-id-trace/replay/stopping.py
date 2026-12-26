"""Retrospective description of the fixed Step 31 Bell ledger."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile
from compare import HERE, PACKET, parse, write_json

def summarize(rows):
    report={}
    for arm in ('kl','preference'):
        counts={}
        for criterion,a,b in [('first','a_cl_minus_cr_first','b_cl_minus_cr_first'),
                              ('complete','a_cl_minus_cr_complete','b_cl_minus_cr_complete')]:
            qualified={order:[r['step'] for r in rows if r['arm']==arm and r['order']==order and r[a]>0 and r[b]<0]
                       for order in ('AB','BA')}
            counts[criterion] = dict(positive_both_ids=qualified,
                    common_steps=sorted(set(qualified['AB']).intersection(qualified['BA'])))
        report[arm]=counts
    return report

def ledger():
    with zipfile.ZipFile(PACKET) as z:
        hashes={name:h for h,name in (line.split('  ',1) for line in z.read('SHA256SUMS').decode().splitlines())}
        def get(name):
            blob=z.read(name)
            assert hashlib.sha256(blob).hexdigest()==hashes[name]
            return parse(blob)
        pre=get('runs/bell-fit/steps.jsonl'); end=get('runs/bell-fit/diagnostics.jsonl')
        states=[(r,r['from']) for r in pre]+[(r,96) for r in end if r['step']==96]
    rows=[]
    for r, step in states:
        arm,order=r['arm'].split('-')
        d={'arm':arm,'order':order,'step':step}
        for name,col in [('first','first_margin'),('complete','margin')]:
            # Both per-ID axes point towards clapper. B's correct token is cradle.
            a=r['a'][col];b=-r['b'][col]
            d['a_cl_minus_cr_'+name]=a;d['b_cl_minus_cr_'+name]=b
            d['id_effect_'+name]=a-b;d['shared_'+name]=(a+b)/2
        rows.append(d)
    assert len(rows)==4*97
    rows.sort(key=lambda r:(r['arm'],r['order'],r['step']))
    with (HERE/'historical-states.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    return rows

if __name__=='__main__':
    print(json.dumps(report:=summarize(ledger())))
    write_json(HERE/'historical-stopping.json',report)
