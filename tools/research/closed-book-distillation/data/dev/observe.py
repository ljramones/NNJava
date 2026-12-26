"""Run after locked development jobs have both exited successfully."""
from pathlib import Path
import json
import sys
from check import gate,canary
home=Path(__file__).resolve().parents[2]
target=home/'data/dev/observed-gate.json'
a=home/'runs/dev-parent/answers.jsonl';b=home/'runs/dev-source/answers.jsonl'
for phase in ['dev-parent','dev-source']:
    records=sorted((home/'control/queue').glob('*-'+phase+'.done.json'))
    assert records and json.loads(records[-1].read_text())['exit']==0,phase
g=gate(a,b);c=canary(a,b);result=dict(source_readiness=g,canary_selection=c)
target.write_text(json.dumps(result,indent=2)+'\n')
if c['selected']:
    rows=[json.loads(s) for s in (home/'data/dev/canary.jsonl').read_text().splitlines()]
    row,=[r for r in rows if r['id']==c['selected']]
    (home/'control/chosen-development.jsonl').write_text(json.dumps(row)+'\n')
print(json.dumps({'gate':{k:v for k,v in g.items() if k!='rows'},'canary':c}))
