"""Create a side-by-side CSV of the actual cold replies and a measured work CSV."""
from collections import defaultdict
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l]
def write(p,rs):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n')
        w.writeheader();w.writerows(rs)
def export():
    data=[]
    for z in ['score/results-bell/items.jsonl','score/results/items.jsonl']:
        if (ROOT/z).is_file():data+=rows(ROOT/z)
    groups=defaultdict(dict)
    for r in data:
        if r['template']=='retention' or r['side'] not in ('a','b'):continue
        key=tuple(r[k] for k in ('sample','pair','template','arm','order','step'))
        assert r['side'] not in groups[key]
        groups[key][r['side']]=r
    table=[]
    for k,s in sorted(groups.items()):
        assert set(s)=={'a','b'}
        r=dict(zip(('sample','document','question','learner','order','step'),k));r['complete_pair']=all(v['correct'] for v in s.values())
        for side,answer in sorted(s.items()):
            for name,value in [('id',answer['case_id']),('expected',' / '.join(answer['gold'])),('generated',answer['generated']),('worker_correct',answer['field_correct'][0]),('object_correct',answer['field_correct'][1]),('correct',answer['correct']),('stop',answer['stop'])]:
                r[f'{side}_{name}']=value
        table.append(r)
    write(ROOT/'handoff/pair-answers.csv',table)
    costs=[]
    for j in json.loads((ROOT/'control/jobs.json').read_text()):
        run=ROOT/'runs'/f"{j['pair']}-{j['phase']}"
        w=json.loads((run/'work.json').read_text())
        if j['phase']=='fit':
            for arm,a in w['arms'].items():
                costs.append(dict(document=j['pair'],phase='fit',arm=arm,optimizer_steps=96,trained_head_positions=a['backwards'],read_only_head_positions=a['extra_diagnostic_heads'],step_compute_seconds=a['compute_ns']/1e9,equal_capture_share_seconds=w['capture_ns']/4e9,phase_wall_seconds=j['seconds']))
        else:
            costs.append(dict(document=j['pair'],phase='cold',arm='all checkpoints',optimizer_steps=0,trained_head_positions=0,read_only_head_positions='',step_compute_seconds='',equal_capture_share_seconds='',phase_wall_seconds=j['seconds']))
    write(ROOT/'handoff/costs.csv',costs)
    print(len(table),'pair conditions;',len(costs),'cost rows')
if __name__=='__main__':export()
