"""Offline replay and paired timing from raw Step 36 requests, independently of factual grading."""
from base64 import b64decode
from collections import defaultdict
from hashlib import sha256
import csv
import json
from pathlib import Path
from statistics import median,quantiles
import struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def lines(path):return [json.loads(l) for l in path.read_text().splitlines()]
def tsv(path):return [l.split('\t') for l in path.read_text().splitlines()]
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def write_rows(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def sha(s):return sha256(s.encode('utf8')).hexdigest()
def ihash(ids):return sha256(struct.pack('<'+'i'*len(ids),*ids)).hexdigest()
def stats(xs):
    qs=quantiles(xs,n=10,method='inclusive')
    return {'median':median(xs),'p10':qs[0],'p90':qs[-1]}
def main():
    anchors={r['example_key']:r for r in lines(ROOT/'data/anchors.jsonl')}
    catalog={(r['case_key'],r['arm']):r for r in lines(ROOT/'control/prompt-catalog.jsonl')}
    index={r['example_key']:r for r in lines(ROOT/'data/index.jsonl')}
    schedule=tsv(ROOT/'native/schedule.tsv');lookups={};replays=[];pairs=[];checks=[]
    for stage in ('initial','reopened'):
        ledger=lines(ROOT/f'runs/{stage}/answers.jsonl'); runspec=[r for r in schedule if r[0]==stage]
        assert len(ledger)==2*len(runspec)
        for i,(mode,k,phase,first) in enumerate(runspec):
            rows=ledger[2*i:2*i+2];ix=index[k]
            assert tuple(x['index'] for x in rows)==(i*2,i*2+1)
            assert [x['arm'] for x in rows]==[first, 'candidate' if first=='baseline' else 'baseline']
            for j,r in enumerate(rows):
                assert r['case_key']==k and r['stage']==phase and r['slot']==j
                assert r['returned_id']==r['requested_id']==ix['record_id'] and r['source_sha256']==ix['source_sha256'] and r['revision']==ix['revision']
                assert r['generator_calls']==r['sessions']==r['prefills']==1 and r['decodes']==len(r['emitted_ids'])-1
                assert r['stop']=='eog' and r['emitted_ids'][-1] in (128001,128008,128009) or r['stop']=='cap' and len(r['emitted_ids'])==32
                assumed=catalog[k,r['arm']]
                assert r['rendered_prompt']==assumed['prompt'] and r['prompt_ids']==assumed['prompt_ids']
                assert r['rendered_sha256']==sha(r['rendered_prompt']) and r['prompt_sha256']==ihash(r['prompt_ids']) and r['question_sha256']==sha(assumed['question'])
                assert 0<r['lookup_ns']<r['ttft_ns']<=r['end_to_end_ns']
                if r['arm']=='baseline' and k in anchors:
                    a=anchors[k]; fields=['emitted_ids','generated','prompt_ids','prompt_sha256','source_sha256','revision','returned_id','stop']
                    replays.append(dict(case_key=k,identical=all(r[s]==a[s] for s in fields),mismatched_fields=','.join(s for s in fields if r[s]!=a[s])))
                assert (k,r['arm']) not in lookups
                lookups[k,r['arm']]=r
            stock,test=(lookups[k,arm] for arm in ('baseline','candidate'))
            assert stock['rendered_prompt'].split('<|eot_id|>',1)[1]==test['rendered_prompt'].split('<|eot_id|>',1)[1]
            pairs.append(dict(case_key=k,cohort=ix['cohort'],phase=phase,view=ix['view'],pair=ix['pair'],first=first,
                              input_stock=len(stock['prompt_ids']),input_candidate=len(test['prompt_ids']),
                              output_stock=len(stock['emitted_ids']),output_candidate=len(test['emitted_ids']),
                              ttft_stock_ms=stock['ttft_ns']/1e6,ttft_candidate_ms=test['ttft_ns']/1e6,
                              ttft_delta_ms=(test['ttft_ns']-stock['ttft_ns'])/1e6,complete_stock_ms=stock['end_to_end_ns']/1e6,
                              complete_candidate_ms=test['end_to_end_ns']/1e6,complete_delta_ms=(test['end_to_end_ns']-stock['end_to_end_ns'])/1e6))
    assert len(lookups)==len(catalog)==544 and len(pairs)==272 and len(replays)==96
    fresh=[r for r in pairs if r['cohort']=='fresh']
    assert len(fresh)==80
    for p in {r['pair'] for r in fresh}:
        for v in {r['view'] for r in fresh}:
            assert sorted(r['first'] for r in fresh if r['pair']==p and r['view']==v)==['baseline','candidate']
    subsets={'all':pairs,'fresh':fresh,'non-fresh':[r for r in pairs if r['cohort']!='fresh']}
    for arm in ['baseline','candidate']:
        subsets['fresh/'+arm+'-first']=[r for r in fresh if r['first']==arm]
    for v in sorted({r['view'] for r in fresh}):
        subsets['fresh/'+v]=[r for r in fresh if r['view']==v]
    for p in ['v1','live','reopened']:
        subsets['historical/'+p]=[r for r in pairs if r['cohort']!='fresh' and r['phase']==p]
    for label,members in subsets.items():
        row={'observations':label,'pairs':len(members)}
        for prefix in ['input_stock','input_candidate','output_stock','output_candidate','ttft_stock_ms','ttft_candidate_ms','ttft_delta_ms',
                       'complete_stock_ms','complete_candidate_ms','complete_delta_ms']:
            row.update({prefix+'_'+stat:t for stat,t in stats([r[prefix] for r in members]).items()})
        checks.append(row)
    write_rows(HERE/'native-replay.csv',replays);write_rows(HERE/'paired-times.csv',pairs);write_rows(HERE/'timing-summary.csv',checks)
    f=next(q for q in checks if q['observations']=='fresh')
    report=dict(known_requests=len(lookups),catalog_tokens_and_prompt_parity=len(lookups),control_anchor_matches=sum(x['identical'] for x in replays),
                control_anchor_total=len(replays),fresh=f,extra_input_token_counts=sorted({r['input_candidate']-r['input_stock'] for r in pairs}))
    save(HERE/'native-audit.json',report)
    print(json.dumps(report))
if __name__=='__main__':main()
