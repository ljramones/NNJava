"""Check every open model output against the frozen rubric and token ledgers."""
from pathlib import Path
import csv,hashlib,json,math,sys
from collections import Counter,defaultdict
M=Path(__file__).resolve().parent; D=M.parent/'data'; R=M/'results'
sys.path.insert(0,str(D))
from rubric import score_generated
def lines(p):return [json.loads(v) for v in p.read_text().splitlines() if v]
def main():
    assert not (R/'sealed').exists()
    summaries=[]; checks={}
    for split,source in [('train','train'),('train-screen','train'),('promotion','promotion'),('fresh','fresh'),('wording','wording-open')]:
        fixture={r['id']:r for r in lines(D/(source+'.jsonl'))}
        assert all(r['split']!='sealed' for r in fixture.values())
        token_input={r['id']:r for r in json.loads((R/(('train' if split=='train-screen' else split)+'-inputs.json')).read_text())}
        for path in sorted((R/split).glob('*.jsonl')):
            rows=lines(path)
            assert len(rows)==len(fixture) and set(fixture)=={r['id'] for r in rows}
            pairs=defaultdict(list);choice_pairs=defaultdict(list)
            for r in rows:
                f=fixture[r['id']];t=token_input[r['id']]
                assert f['answer']==r['gold'] and bool(r['correct'])==score_generated(r['generated'],f['answer'])
                assert r['candidate_ids']==t['choices'] and len(t['ids'])==r['prompt_tokens']
                assert 1<=r['new_tokens']<=8 and len(r['generated_ids'])==r['new_tokens']
                assert math.isfinite(r['seconds']) and r['seconds']>0
                assert r['work_token_passes']==int(r['passes']*(r['prompt_tokens']*r['new_tokens']+(r['new_tokens']*(r['new_tokens']-1))//2))
                z=r['candidate_scores'];i=max(range(4),key=z.__getitem__); target=f['choices'].index(f['answer'])
                assert f['choices'][i]==r['choice'] and (r['choice']==r['gold'])==r['choice_correct']
                assert r['margin']==z[target]-max(x for j,x in enumerate(z) if j!=target)
                pairs[f['pair_id']].append(r['correct']);choice_pairs[f['pair_id']].append(r['choice_correct'])
            assert all(len(v)==2 for v in pairs.values())
            summaries.append({'split':split,'action':path.stem,'items':len(rows),'pairs':len(pairs),'gen_correct':sum(r['correct'] for r in rows),'gen_pairs':sum(all(v) for v in pairs.values()),'choice_correct':sum(r['choice_correct'] for r in rows),'choice_pairs':sum(all(v) for v in choice_pairs.values()),'seconds':sum(r['seconds'] for r in rows),'token_passes':sum(r['work_token_passes'] for r in rows)})
            checks[str(path.relative_to(M))]=hashlib.sha256(path.read_bytes()).hexdigest()
    with (M/'open-stage-metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    (M/'open-audit.json').write_text(json.dumps({'verified_rows':sum(s['items'] for s in summaries),'verified_ledgers':len(checks),'sealed_model_measurements':0,'sha256':checks},indent=2)+'\n')
    print(len(summaries),sum(s['items'] for s in summaries))
if __name__=='__main__':main()
