"""Check the selected configurations against the frozen per-item MPS predictions."""
import argparse, collections, json
from pathlib import Path
def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(x) for x in path.read_text().splitlines()]
def verify(r):
    p=r/'policy/results'; z=read(p/'frozen-training.json')
    results={}
    for stage in ('fresh','sealed'):
        file=p/('contest-a-'+stage+'.json')
        if not file.exists():continue
        db=read(file)
        truth={x['id']:x for x in rows(r/'data'/(stage+'.jsonl'))}
        arms={a:{x['id']:x for x in rows(r/'model/results'/stage/(a+'.jsonl'))} for a in z['actions']}
        def score(a,prob):
            pairs=collections.defaultdict(list)
            for key,x in truth.items():
                if x['problem']==prob and x['partition']=='test':
                    pairs[x['pair_id']].append(arms[a][key]['correct'])
            assert len(pairs)==2 and all(len(v)==2 for v in pairs.values())
            return sum(all(v) for v in pairs.values())
        armcounts={}
        for name,obs in db['case_ledgers'].items():
            assert len(obs)==len({d['problem'] for d in truth.values()})==len({o['problem'] for o in obs})
            solved,base,gain,loss,trial_count=0,0,0,0,0
            for trial in obs:
                pr=trial['problem'];sc=score(trial['selected'],pr);before=score('q4_d4',pr)
                assert sc/2==trial['held'][0] and before/2==trial['base'][0]
                assert trial['gain']==(sc-before)/2
                assert len(trial['trials'])<=z['trial_budget']['trial_limit']
                assert trial['work']['pass_tokens']<=z['trial_budget']['pass_token_ceiling']
                solved+=sc;base+=before;gain+=int(sc>before);loss+=int(sc<before);trial_count+=len(trial['trials'])
            assert solved/(2*len(obs))==db['arms'][name]['mean_quality']
            armcounts[name]=dict(complete_pairs=solved,total_pairs=len(obs)*2,untouched_complete_pairs=base,problems_improved=gain,problems_worsened=loss,problems_tied=len(obs)-gain-loss,candidate_trials=trial_count)
        results[stage]=armcounts
    assert 'fresh' in results
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.write_text(json.dumps(verify(a.root),indent=2)+'\n')
