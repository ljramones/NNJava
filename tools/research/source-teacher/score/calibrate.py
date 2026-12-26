"""Freeze an operating point using only development model trajectories, without answer labels."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime, timezone

SCORE=Path(__file__).resolve().parent
RESULTS=SCORE.parent/'model/results'

def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_once(path, record):
    if path.exists():
        previous=json.loads(path.read_text())
        common = set(record)-{'utc'}
        if {k:record[k] for k in common} != {k:previous[k] for k in common}:
            raise ValueError(f'Conflicting calibration at {path}')
        return previous
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)
    return record

def freeze(which):
    phase,arm,output = ('dev','student','frozen-tau.json') if which=='tau' else ('devswitch','jsd','frozen-rate.json')
    pos_path=RESULTS/phase/'positions.jsonl'
    answer_path=RESULTS/phase/'answers.jsonl'
    completed={r['id']:r for r in records(answer_path) if r['arm']==arm}
    positions=[r for r in records(pos_path) if r['arm']==arm]
    if len(completed)!=32:
        raise ValueError(f'Expected 32 complete development requests, saw {len(completed)}')
    if len(positions)!=sum(a['position_count'] for a in completed.values()):
        raise ValueError('Position and answer counts disagree')
    js=[float(row['jsd']) for row in positions]
    if not all(math.isfinite(x) and -1e-12<=x<=math.log(2)+1e-10 for x in js):
        raise ValueError('Invalid full-vocabulary Jensen-Shannon divergence in nats')
    dist=sorted(set(js)); n=len(js)
    common=dict(phase=phase,arm=arm,positions=n,requests=len(completed),
                source_sha256=sha(pos_path),answers_sha256=sha(answer_path),
                protocol_sha256=sha(SCORE/'protocol.json'),
                utc=datetime.now(timezone.utc).isoformat(),uses_answer_labels=False)
    if which=='tau':
        cuts=[(left+right)/2 for left,right in zip(dist, dist[1:])]
        if cuts:
            tau=min(cuts,key=lambda x:(abs(sum(v>=x for v in js)/n-.5),-x))
        else:
            tau=dist[0]
        selected=sum(v>=tau for v in js)
        record=dict(**common,threshold=tau,threshold_rule='teacher iff JSD >= threshold',target_prevalence=0.5,
                    shadow_rate=selected/n,shadow_selected=selected,distinct_values=len(dist),
                    degenerate=(not cuts) or selected in (0,n),range=[min(js),max(js)])
    else:
        tau=json.loads((SCORE/'frozen-tau.json').read_text())['threshold']
        selected=sum(bool(r['teacher']) for r in positions)
        assert all(bool(row['teacher']) == (row['jsd']>=tau) for row in positions)
        record=dict(**common,rate=selected/n,dev_jsd_selected=selected,
                    degenerate=selected in (0,n),seeds=[26001,26002,26003,26004],threshold=tau)
    return write_once(SCORE/output, record)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parameter',choices=['tau','rate'])
    args=p.parse_args()
    print(json.dumps(freeze(args.parameter),indent=2))
