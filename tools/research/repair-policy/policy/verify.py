"""Independent recalc of evaluated cold-contest case scores from the frozen text rubric."""
from pathlib import Path
import json, sys, collections, hashlib
from core import HOME,DATA,MODEL,BASE,load,rows,sha,save
sys.path.insert(0,str(DATA))
from rubric import score_generated

def main():
    results=HOME/'results'
    z=load(results/'frozen-training.json')
    v=load(results/'promotion.json')
    for n,h in z['policy_sources'].items(): assert sha(HOME/n)==h,n
    assert sha(HOME/'protocol.json')==z['protocol_hash']
    for n,h in z['training_source_hashes'].items(): assert sha(MODEL/'train'/n)==h,n
    case_count=obs=0
    hits={}
    for scope in ('fresh','sealed'):
        af=results/f'contest-a-{scope}.json'
        if not af.exists(): continue
        d=rows(DATA/(scope+'.jsonl'))
        parts=collections.defaultdict(list)
        for r in d:parts[r['problem'],r['partition']].append(r)
        pred={}
        for a in z['actions']: pred[a]={r['id']:r['generated'] for r in rows(MODEL/scope/(a+'.jsonl'))}
        def cold_quality(problem,arm):
            rates=collections.defaultdict(list)
            for r in parts[(problem,'test')]:
                rates[r['pair_id']].append(score_generated(pred[arm][r['id']],r['answer']))
            assert len(rates)==2 and all(len(p)==2 for p in rates.values())
            return sum(all(v) for v in rates.values())/len(rates)
        a=load(af);processes={}
        for key,cases in a['case_ledgers'].items():
            if key in ('parent','continuation','successor','final-rule-from-start'):
                processes[key]=len({r['proposer_process']['pid'] for r in cases})
                assert all(r['proposer_process']['fresh_per_problem'] for r in cases)
            for r in cases:
                assert r['held'][0]==cold_quality(r['problem'],r['selected'])
                assert r['base'][0]==cold_quality(r['problem'],BASE)
                assert r['work']['pass_tokens']<=z['trial_budget']['pass_token_ceiling']
                case_count+=1;obs+=len(parts[(r['problem'],'test')])
        b=load(results/f'contest-b-{scope}.json')
        if 'events' in b:
            covered=[]
            for group in b['events']:covered.extend(group['diagnosis_problems']+group['test_problems'])
            assert len(covered)==len(set(covered))==16
            bc=load(results/f'contest-b-{scope}-cases.json')
            for arm,cases in bc.items():
                assert len(cases)==4
                for instance in cases:
                    for rr in instance['target_cases']:
                        assert rr['held'][0]==cold_quality(rr['problem'],rr['selected'])
                        case_count+=1;obs+=len(parts[(rr['problem'],'test')])
        hits[scope]=dict(arms=list(a['arms']),separate_cold_pids=processes,successor_contest_eligible=v['promoted'])
    out=dict(verified=True,cases_recalculated_from_generated_text=case_count,individual_output_assertions_rescored=obs,verified_hashes=len(z['training_source_hashes'])+len(z['policy_sources'])+1,scopes=hits)
    save(results/'verification.json',out)
    print(json.dumps(out))
if __name__=='__main__':main()
