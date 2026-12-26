"""Independent aggregation from raw responses using the preregistered final-answer grammar."""
import csv
import itertools
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'score'))
from parse import parse

def ledger(path):
    with (ROOT/path).open() as f:
        return [json.loads(line) for line in f]
def ordinary_or_review(row,budget):
    if budget == 'ordinary':
        return row['draft']
    completed = [item for item in (row['draft'],row['review']) if item is not None
                 and item['stop']=='eog' and item['finished_at_ns']<=row['deadline_ns']]
    return completed[-1] if completed else None

def main():
    qual=json.loads((ROOT/'runs/qualification.json').read_text())
    verdict=json.loads((ROOT/'score/out/verdict.json').read_text())
    keys={q['id']:q for q in ledger('data/keys/held.jsonl')}
    log=ledger('runs/test.jsonl')
    budgets=['ordinary','equal'] if qual['accelerated'] else ['ordinary']
    records={}
    for row,budget in itertools.product(log,budgets):
        key=keys[row['id']]
        c=ordinary_or_review(row,budget)
        right=False
        if c is not None:
            choice=parse(c['text'],c['stop'],key['options'],c['thinking_prefilled'])
            right=choice['choice']==key['answer']
        records[budget,row['arm'],key['family'],key['pair_id'],key['side']]=right
    assert len(records)==len(budgets)*len(keys)*len(qual['arms'])
    checks=[]
    with (ROOT/'score/out/contrasts.csv').open() as f:
        for contrast in csv.DictReader(f):
            bud, family, model, ref=map(contrast.get,['budget','family','model','reference'])
            pairs={(fam,pair) for b,arm,fam,pair,side in records if b==bud and (family=='all' or fam==family)}
            def solutions(arm):
                return {p for p in pairs if all(records[bud,arm,*p,s] for s in ('a','b'))}
            m,r=solutions(model),solutions(ref)
            values=dict(n_pairs=len(pairs),model_solved=len(m),reference_solved=len(r),
                        gains=len(m-r),losses=len(r-m),net=len(m)-len(r),both_solved=len(m&r),neither_solved=len(pairs-(m|r)))
            assert all(int(contrast[k])==v for k,v in values.items()),(budget,family,values,contrast)
            checks.append(dict(budget=bud,model=model,reference=ref,family=family,**values))
    if qual['accelerated']:
        rows=[r for r in checks if r['reference']=='qwen' and r['model']=='loopres']
        by={(r['budget'],r['family']):r for r in rows}
        whole=by['equal','all']
        extreme=whole['reference_solved']==whole['model_solved'] and whole['model_solved'] in (0,48)
        passgate=whole['net']>=6 and by['ordinary','all']['net']>0 and all(by['equal',f]['net']>=0 for f in ('fact_swap','rule_sequence'))
        decision='inconclusive_ceiling_or_floor' if extreme else 'advance_reference_prototype' if passgate else 'defer_port'
    else:
        decision='defer_accelerated_cost_and_port'
    assert decision==verdict['decision']
    (ROOT/'audit/score-check.json').write_text(json.dumps(dict(records=len(log),checks=checks,decision=decision),indent=2)+'\n')
    print(f'{len(checks)} paired contrasts reproduced from {len(log)} generation records. Decision: {decision}.')
if __name__=='__main__':
    main()
