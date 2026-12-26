"""Independently rescore the generated item ledgers and complete counterfactual pairs."""
from pathlib import Path
from collections import defaultdict, Counter
import argparse
import json
import sys

def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]
def verify(root,legacy_fixture):
    sys.path.insert(0,str(root/'data'))
    from rubric import extract_answer
    summary = {}
    item_count = 0
    for directory in sorted((root/'model/results').iterdir()):
        if not directory.is_dir():
            continue
        actions = sorted(directory.glob('*.jsonl'))
        if not actions:
            continue
        name = directory.name
        if name == 'legacy':
            truth = {r['id']:(r['gold'],['red','blue','green','black'],r['pair'],'test') for r in rows(legacy_fixture) if r['task']=='two_hop'}
        else:
            dataset = ('train' if name=='train-screen' else name)+'.jsonl'
            source=root/'data'/dataset
            if name=='wording' and (root/'data/wording-open.jsonl').exists() and len(rows(actions[0]))!=len(rows(source)):
                source=root/'data/wording-open.jsonl'
            truth = {r['id']:(r['answer'],r['choices'],r['pair_id'],r['partition']) for r in rows(source)}
        metrics={}
        for path in actions:
            seen=set()
            groups=defaultdict(list)
            c=Counter()
            for r in rows(path):
                ident=r['id'];ans,choices,pair,part=truth[ident]
                assert ident not in seen
                seen.add(ident)
                assert r['action']==path.stem
                generated=extract_answer(r['generated'])
                isright = (generated==ans)
                assert r['correct'] == isright and r['gold']==ans,(path,ident)
                scores=r['candidate_scores']
                best=max(range(len(scores)),key=scores.__getitem__)
                assert choices[best]==r['choice'] and (choices[best]==ans)==r['choice_correct']
                gi=choices.index(ans)
                assert scores[gi]-max(x for i,x in enumerate(scores) if i!=gi)==r['margin']
                groups[part,pair].append(isright)
                c['correct_items']+=isright;c['recognized_color']+=generated is not None;c['items']+=1
                c['choice_correct']+=(choices[best]==ans)
            assert seen==set(truth)
            assert all(len(v)==2 for v in groups.values())
            c['pairs']=len(groups)
            c['complete_pairs']=sum(all(v) for v in groups.values())
            for (partition,_),v in groups.items():
                c[partition+'_pairs']+=1;c[partition+'_complete']+=all(v)
            metrics[path.stem]=dict(c)
            item_count+=len(seen)
        summary[name]=metrics
    return {'verified_generated_item_records':item_count,'by_phase':summary}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('research_root',type=Path);p.add_argument('legacy_fixture',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(verify(a.research_root,a.legacy_fixture),indent=2)+'\n')
