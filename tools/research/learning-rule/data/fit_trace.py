"""Describe first live rollout of each teaching exposure before its optimizer update. No held-out data."""
import collections
import json
from pathlib import Path
from grade import extract,rows,save
ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent/'runs'
def trace(task):
    keys={k['id']:k for k in rows(ROOT/'selected'/task/'eval-keys.jsonl') if k['view']=='teach'}
    model=RUNS/('fix-'+task);assert (model/'complete.json').is_file()
    stages=collections.defaultdict(list)
    positions=rows(model/'positions.jsonl')
    for p in positions:
        if p['rollout']==0:stages[p['update_before']].append(p)
    samples=[]
    for idx,stage in sorted(stages.items()):
        k=keys[stage[0]['id']]
        text=''.join(s['piece'] for s in stage if not s['eog'])
        values,_=extract(text,k['fields'])
        ok=[a==b['answer'] for a,b in zip(values,k['fields'])]
        samples.append(dict(update=idx,epoch=stage[0]['epoch'],id=k['id'],side=k['side'],correct=all(ok),fields=ok,eog=stage[-1]['eog'],generated=text))
    assert len(samples)==96
    by_quarter={}
    for j in range(4):
        window=samples[j*24:(j+1)*24]
        by_quarter[str(j+1)]={side:dict(exposures=12,correct=sum(r['correct'] for r in window if r['side']==side),
             ended_naturally=sum(r['eog'] for r in window if r['side']==side)) for side in 'ab'}
        # These two samples occur one update apart. The static midpoint/end evaluations are primary.
        by_quarter[str(j+1)]['both_sides_correct_one_update_apart']=sum(a['correct'] and b['correct'] for a,b in zip(window[::2],window[1::2]))
    return dict(quarter_by_12_epochs=by_quarter,records=samples,interpretation='One ordinary first rollout per training exposure before its update; fresh hidden states, labels joined offline. Adjacent sides in an epoch are one optimizer update apart and cannot establish both under the same weights. See actual frozen checkpoints for selective recall.')
if __name__=='__main__':
    import sys
    save(Path(sys.argv[1]),{key:trace(key) for key in sys.argv[2:]})
