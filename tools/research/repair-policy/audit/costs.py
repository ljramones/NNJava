"""Account for wall occupancy, successful generation, retries and cached feature preparation."""
from pathlib import Path
from datetime import datetime
import collections,json,argparse

def duration(a,b):return (datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()
def result(root):
    jobs=[]
    for f in sorted((root/'control/queue').glob('*.done.json')):
        obj=json.loads(f.read_text())
        jobs.append(dict(job=f.name.split('.')[0],start=obj['start'],end=obj['end'],exit=obj['exit'],seconds=duration(obj['start'],obj['end'])))
    jobs.sort(key=lambda r:r['start'])
    assert all(a['end']<=b['start'] for a,b in zip(jobs,jobs[1:]))
    tokens=collections.defaultdict(lambda:collections.Counter())
    for p in (root/'model/results').glob('*/*.jsonl'):
        for line in p.open():
            row=json.loads(line);c=tokens[p.parent.name]
            c['generations']+=1;c['generated_tokens']+=row['new_tokens'];c['pass_tokens']+=row['work_token_passes'];c['measured_generation_seconds']+=row['seconds']
    feat=json.loads((root/'model/results/features-cost.json').read_text())['features']
    locks=[]
    for name in ('lock','released','native-lock','native-released'):
        path=root/'control'/(name+'.json')
        if path.exists():locks.append((name,json.loads(path.read_text())))
    return dict(jobs=jobs,successful_job_process_seconds=sum(x['seconds'] for x in jobs if x['exit']==0),failed_job_process_seconds=sum(x['seconds'] for x in jobs if x['exit']!=0),first_job_to_last_job_elapsed_seconds=duration(jobs[0]['start'],jobs[-1]['end']),intervals_nonoverlapping=True,phase_generation=dict(tokens),feature_bank=dict(strings=len(feat),pass_tokens=sum(r['token_passes'] for r in feat.values()),seconds=sum(r['seconds'] for r in feat.values())),lock_records=locks,notes=['Generation is timed synchronous MPS work. Phase job wall time includes loading, preparation and process startup. The feature and generation figures are contained within the job timings.','Proposal and virtual trial budgets are in the policy ledgers. Offline evaluation reuses deterministic predictions across policies; adding those numerical evaluation budgets to actual GPU time would double count.'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(result(a.root),indent=2)+'\n')
