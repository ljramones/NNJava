"""Replay the development-only stopping diagnosis from token logs; never reads sealed panels."""
import json
from collections import Counter
from pathlib import Path
import sys

def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
r=Path(sys.argv[1]);out=Path(sys.argv[2]);d=r/'runs'
key=read(r/'control/development-gate.json')['canary']
get=lambda run,filename: [x for x in lines(d/run/filename) if x['id']==key]
teacher=get('dev-source','positions.jsonl')
train=get('dev-train','positions.jsonl')
reloaded=get('dev-reload','positions.jsonl')
hot=get('dev-train','inprocess-positions.jsonl')
first_div=next((i for i,(a,b) in enumerate(zip(teacher,reloaded)) if a['token']!=b['token']),None)
assert len(hot)==len(reloaded) and all(p['student_logits_sha256']==q['student_logits_sha256'] and p['token']==q['token'] for p,q in zip(hot,reloaded))
by_update={}
for row in train:by_update.setdefault(row['update_before'],[]).append(row)
seq=[p['token'] for p in teacher]
follows=lambda v:len(v)<=len(seq) and [p['token'] for p in v]==seq[:len(v)]
result=dict(id=key,source_path=[dict(pos=p['pos'],token=p['token'],piece=p['piece'],eog=p['eog']) for p in teacher],
    supervised_position_counts=dict(Counter(p['pos'] for p in train)),supervised_eog_tokens=sum(p['eog'] for p in train),
    exact_teacher_prefix_epochs=[u+1 for u,v in by_update.items() if follows(v)],
    updates=len(by_update),last_update_kl=[p['kl'] for p in by_update[max(by_update)]],
    cold_matches_teacher_through_positions=first_div,
    first_divergence=dict(position=first_div,source=teacher[first_div]['piece'],reloaded=reloaded[first_div]['piece']),
    reload_identical_vectors=len(reloaded),
    scope='Descriptive curriculum coverage after the predeclared development stop. No additional student, training or evaluation.')
out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
