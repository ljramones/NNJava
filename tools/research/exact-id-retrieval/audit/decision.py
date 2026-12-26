"""Calculate the preregistered pilot decision from individual sibling replies at each lifecycle."""
from collections import defaultdict
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(path.read_text())
def main():
    labels=[json.loads(s) for s in (ROOT/'score/out/items.jsonl').read_text().splitlines()]
    grouped=defaultdict(dict)
    for row in labels:
        if row['phase']=='diagnostic':
            continue
        criteria=(row['natural_end'] and row['extracted']==[row['worker'],row['object']] and
                  (row['view']!='no_list' or row['semantic_no_list']==row['extracted']))
        assert bool(criteria)==row['correct']
        if row['route']=='lookup':
            assert (row['attribution']=='reader')==(row['intended_record'] and row['direct_tokens_match'] and not criteria)
        k=(row['phase'],row['cohort'],row['route'],row['view'],row['pair'])
        assert row['side'] not in grouped[k]
        grouped[k][row['side']]=bool(criteria)
    counts={}
    for (phase,cohort,arm,view,pair),sides in sorted(grouped.items()):
        assert set(sides)=={'a','b'}
        for v in (view,'all'):
            dest=counts.setdefault('/'.join((phase,cohort,arm,v)),dict(passed=0,conditions=0))
            dest['conditions']+=1;dest['passed']+=int(all(sides.values()))
    R=read(ROOT/'audit/routing.json')
    route=R['known_routing_pass'] and R['unknown_pass']; replay=R['replay_total']==R['replay_passed']==24
    fresh=all(counts[f'baseline/fresh/{a}/all']==dict(passed=24,conditions=24) for a in ('direct','lookup'))
    updates=all(counts[f'{p}/fresh/{a}/all']==dict(passed=6,conditions=6) for p in ('live-update','reopened') for a in ('direct','lookup'))
    F=read(ROOT/'score/out/factual-verdict.json')
    assert fresh==F['fresh_baseline_all'] and updates==F['updates_all']
    physical=read(ROOT/'audit/final-store.json')
    store_ok=physical['records']==24 and sum(v==2 for v in physical['revisions'].values())==2
    verdict=dict(routing_pass=route,historical_replay_pass=replay,final_physical_store_pass=store_ok,
                 fresh_factual_pass=fresh,updated_factual_pass=updates,full_pilot_pass=route and replay and store_ok and fresh and updates,
                 conditions_by_cohort=counts)
    (ROOT/'audit/decision.json').write_text(json.dumps(verdict,indent=2)+'\n')
if __name__=='__main__':main()
