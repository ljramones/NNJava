"""Summarize work and cold outcomes from recorded runs, keeping documents as the units."""
from collections import Counter
import json
from pathlib import Path
import sys
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R/'data'))
from grade import extract

def read(path):
    return json.loads(path.read_text())
def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def score_teacher(pair, mode):
    fits=R/'runs'/f'{pair}-{mode}'
    s=rows(fits/'states.jsonl')
    keys=rows(R/'data'/pair/'eval-keys.jsonl')
    out=[]
    for side in (0,1):
        states={tuple(row['prefix']):row for row in s if row['side']==side}
        seq=[]; pieces=[]
        for i in range(128):
            where=states[tuple(seq)]
            seq.append(where['source_top'])
            if where['eog']:
                break
            pieces.append(where['source_piece'])
        assert where['eog']
        k=next(r for r in keys if r['view']=='teach' and r['side']=='ab'[side])
        text=''.join(pieces)
        values,_=extract(text,[{'role':f['role'],'choices':f['choices']} for f in k['fields']])
        gold=[f['answer'] for f in k['fields']]
        out.append(dict(id=k['id'],answer=text,correct=values==gold,length=len(seq),gold=gold))
    return out

def outcome_flat(rs):
    n=len(rs)
    return dict(cases=n,correct=sum(r['correct'] for r in rs),
                correct_worker=sum(r['field_correct'][0] for r in rs),
                correct_object=sum(r['field_correct'][1] for r in rs),eog=sum(r['natural_eog'] for r in rs),
                first_error=dict(Counter(r['first_wrong_field'] or 'none' for r in rs)))
def run():
    queue=[read(p) for p in sorted((R/'control/queue').glob('*.done.json'))]
    assert all(row['exit']==0 for row in queue)
    assert all(a['end']<=b['start'] for a,b in zip(queue,queue[1:]))
    actual=read(R/'control/hardware-complete.json')
    data={'lock':{'jobs':len(queue),'results_all_zero':True,'overlapping':False,'first':queue[0]['start'],'last':queue[-1]['end']}}
    table=[]
    for mode,pairs in [('fixed',actual['fixed_pairs']),('live',actual['live_pairs'])]:
        if not pairs:
            continue
        root=R/'data/results'/mode
        decision=read(root/'decision.json')
        cold=rows(root/'items.jsonl')
        perpair=rows(root/'pairs.jsonl')
        select=lambda rows,pairs,s,o,k:[r for r in rows if r['pair'] in pairs and r['schedule']==s and r['order']==o and r['step']==k]
        train_cost=Counter();eval_cost=Counter();probe_cost=Counter()
        elapsed={'train':0.,'cold':0.}
        maxpeak=0
        checks=Counter()
        source={}
        for pair in pairs:
            train=read(R/'runs'/f'{pair}-{mode}'/'complete.json')
            ev=read(R/'runs'/f'{pair}-{mode}-cold'/'complete.json')
            assert train['pid']!=ev['pid']
            source[pair]=score_teacher(pair,mode)
            train_cost.update(train['native_work']);eval_cost.update(ev['native_work']);probe_cost.update(ev['probe_work'])
            for stat in ['total_optimizer_steps','total_loss_terms']:
                checks[stat]+=train[stat]
            checks['actual_cold_answers']+=ev['answers']
            elapsed['train']+=train['elapsed_seconds'];elapsed['cold']+=ev['elapsed_seconds']
            maxpeak=max(maxpeak,train['peak_bytes']['peak memory footprint'],ev['peak_bytes']['peak memory footprint'])
        numbers={}
        for cohort in [['bell'],[p for p in pairs if p!='bell']]:
            if not cohort:
                continue
            section=cohort[0] if len(cohort)==1 else 'fresh'
            for sched,order in [('start','common')]+[(s,o) for s in ['alternating','joint'] for o in ['AB','BA']]:
                for k in ([0] if sched=='start' else [48,96]):
                    ledger=select(cold,cohort,sched,order,k)
                    brief=select(perpair,cohort,sched,order,k)
                    assert len(ledger)==10*len(cohort)
                    x={}
                    for view in ['teach','test']:
                        x[view]=outcome_flat([r for r in ledger if r['task']=='two' and r['view']==view])
                        x[view]['complete_pairs']=sum(r['summary'][view]['complete'] for r in brief)
                        x[view]['by_pair']={r['pair']:r['summary'][view]['complete'] for r in brief}
                    ret=[r for r in ledger if r['task']=='retention']
                    x['retention']=dict(correct=sum(r['correct'] for r in ret),total=len(ret),
                            lost_from_start=sum(len(r['vs_parent']['retention']['losses']) for r in brief),
                            gained_from_start=sum(len(r['vs_parent']['retention']['gains']) for r in brief))
                    numbers[f'{section}/{sched}/{order}/{k}']=x
        data[mode]=dict(teacher_answers=source,counts=dict(checks),fit_forwards=dict(train_cost),cold_forwards=dict(eval_cost),
                        auxiliary_feature_forwards=dict(probe_cost),elapsed_seconds=elapsed,max_peak_bytes=maxpeak,cold_results=numbers)
    out=R/'audit/measurements.json'
    out.write_text(json.dumps(data,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    run()
