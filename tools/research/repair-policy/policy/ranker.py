"""Cold ranker. The only runtime inputs on stdin are aggregate support evidence and allowed choices."""
import json, os, sys
from core import Bank,Head,HOME,load,sha,DIAGNOSTICS
import numpy as np
name=sys.argv[1]
assert name in ('parent','successor','continuation','final-rule-from-start','parent-reload')
path=HOME/'results'/(name+'.weights.json')
model=Head.restore(load(path));bank=Bank()
harness=HOME/'results'/(name+'.rule.json')
rule=load(harness)
assert rule['assign_action_omission_credit']==bool(int(rule['rule'][1:])&1) and rule['balance_failure_categories']==bool(int(rule['rule'][1:])&2)
print(json.dumps(dict(pid=os.getpid(),weights_sha256=sha(path),harness_sha256=sha(harness),persisted_rule=rule['rule'])),flush=True)
for line in sys.stdin:
    q=json.loads(line)
    assert set(q)=={'evidence','kind','menu'}
    assert len(q['evidence'])==len(DIAGNOSTICS) and q['kind'] in ('rule','repair')
    rank,scores=model.ranked(bank,np.asarray(q['evidence']),q['menu'],q['kind'])
    print(json.dumps(dict(rank=rank,scores=scores),allow_nan=False),flush=True)
