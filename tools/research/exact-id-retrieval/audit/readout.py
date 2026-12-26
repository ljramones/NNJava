"""Verify actual known/unknown routing against the direct manifests and summarize paired latency."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles
import struct
from inputs import ROOT, DATA, rows, source_records, tsv

OUT=ROOT/'audit'
def save_json(path, value):
    path.write_text(json.dumps(value,indent=2)+'\n')
def csvwrite(path, records):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        writer.writeheader();writer.writerows(records)
def hashids(ids):
    return hashlib.sha256(struct.pack('<'+'i'*len(ids),*ids)).hexdigest()
def stats(values, scale=1):
    x=[v/scale for v in values]
    q=quantiles(x,n=10,method='inclusive') if len(x)>1 else [x[0]]*9
    return dict(n=len(x),median=median(x),p10=q[0],p90=q[-1],min=min(x),max=max(x))

def main():
    base=source_records(DATA/'direct-v1.tsv');current=source_records(DATA/'direct-v2.tsv')
    index={r['example_key']:r for r in rows(DATA/'requests-index.jsonl')}
    anchors={(r['record_id'],r['view']):r for r in rows(ROOT/'control/step34-reference.jsonl')}
    life={s:json.loads((ROOT/'runs'/s/'lifecycle.json').read_text()) for s in ('ingest','baseline','reopened','warm')}
    assert len({r['pid'] for r in life.values()})==4
    ledgers=[]
    for s in ('baseline','reopened','warm'):
        r=rows(ROOT/'runs'/s/'answers.jsonl')
        assert len(r)==life[s]['calls'] and sum(y['generator_calls'] for y in r)==life[s]['reader_invocations']
        ledgers.extend(r)
    stages=Counter(r['phase'] for r in ledgers)
    assert stages==dict(baseline=217,diagnostic=1,**{'live-update':25},reopened=25,warmup=16,warm=96),stages
    known=defaultdict(dict);hist=[];unknown=[];pairs=[];lag=[];single=0
    for r in ledgers:
        phase,route,key = r['phase'],r['route'],r['example_key']
        if key=='missing':
            assert route=='lookup'
            unknown.append(dict(phase=phase,requested_id=r['requested_id'],passes=r['status']=='missing' and r['generator_calls']==0 and r['sessions']==0 and r['prefills']==0 and r['decodes']==0 and r['emitted_ids']==[] and r['prompt_ids'] is None and r['returned_id'] is None))
            continue
        ix=index[key]
        assert r['requested_id']==ix['record_id'] and r['status']=='answered'
        assert r['sessions']==r['prefills']==r['generator_calls']==1 and r['decodes']==len(r['emitted_ids'])-1
        assert len(r['emitted_ids'])<=32 and (r['stop']=='cap')==(len(r['emitted_ids'])==32 and r['emitted_ids'][-1] not in (128001,128008,128009))
        assert hashids(r['prompt_ids'])==r['prompt_sha256'] and 0<r['ttft_ns']<=r['end_to_end_ns']
        if phase=='diagnostic':
            sibling=next(i for i in index.values() if i['pair']==ix['pair'] and i['side']!=ix['side'])
            assert r['requested_id']!=r['returned_id']==sibling['record_id'] and r['source_sha256']==base[sibling['record_id']]['digest'] and route=='sibling-text'
            continue
        if route=='id-alone':
            assert r['revision'] is None and r['returned_id'] is None and r['source_sha256'] is None and phase=='baseline'
            single+=1
            continue
        assert route not in known[phase,key]
        known[phase,key][route]=r
        if phase=='baseline' and route=='direct' and ix['cohort']=='open':
            a=anchors[ix['record_id'],ix['view']]
            hist.append(dict(example=key,prompt_identical=r['prompt_ids']==a['prompt_ids'],emissions_identical=r['emitted_ids']==a['emitted_ids'],stop_identical=r['stop']==a['stop'],text_identical=r['generated']==a['generated']))
    assert single==72 and len(hist)==24 and len(unknown)==3
    for (phase,key),group in known.items():
        assert set(group)=={'direct','lookup'}
        a,b=group['direct'],group['lookup']
        ix=index[key]; rid=ix['record_id']
        src=(base if phase=='baseline' else current)[rid]
        expected=all(x['returned_id']==rid and x['revision']==src['revision'] and x['source_sha256']==src['digest'] and x['record_matches_manifest'] for x in (a,b))
        prompt=a['prompt_ids']==b['prompt_ids'] and all(x['prompt_matches_before_decode'] and x['expected_prompt_sha256']==x['prompt_sha256'] for x in (a,b))
        outputs=a['emitted_ids']==b['emitted_ids'] and a['generated']==b['generated'] and a['stop']==b['stop']
        pairs.append(dict(phase=phase,example_key=key,cohort=ix['cohort'],requested_id=rid,expected_revision=src['revision'],returned_revision=b['revision'],
                          record_ok=expected,prompt_ok=prompt,output_ok=outputs,passes=expected and prompt and outputs))
        if phase=='warm':
            assert abs(a['index']-b['index'])==1 and {a['slot'],b['slot']}=={0,1}
            lag.append(dict(example_key=key,direct_first=a['slot']==0,direct_ttft_ns=a['ttft_ns'],lookup_ttft_ns=b['ttft_ns'],
                            lookup_only_ns=b['lookup_ns'],delta_ns=b['ttft_ns']-a['ttft_ns']))
    assert len(lag)==len({x['example_key'] for x in lag})==48 and sum(x['direct_first'] for x in lag)==24
    byphase={s:dict(tested=len(rs),passed=sum(x['passes'] for x in rs)) for s in ('baseline','live-update','reopened','warmup','warm')
             for rs in [[x for x in pairs if x['phase']==s]]}
    assert [v['tested'] for v in byphase.values()]==[72,12,12,8,48]
    csvwrite(OUT/'routing.csv',pairs);csvwrite(OUT/'historical.csv',hist);csvwrite(OUT/'unknown.csv',unknown);csvwrite(OUT/'latency-pairs.csv',lag)
    routing=dict(known_pairs=len(pairs),known_passed=sum(x['passes'] for x in pairs),phases=byphase,unknown_passed=sum(r['passes'] for r in unknown),
                 unknown_requests=len(unknown),known_routing_pass=all(r['passes'] for r in pairs),unknown_pass=all(r['passes'] for r in unknown),
                 replay_passed=sum(all(v for k,v in r.items() if k!='example') for r in hist),replay_total=len(hist),
                 total_requests=len(ledgers),answered=sum(x['generator_calls'] for x in ledgers))
    save_json(OUT/'routing.json',routing)
    lat={}
    for k in ('direct_ttft_ns','lookup_ttft_ns','delta_ns'):
        lat[k.replace('_ns','_ms')]=stats([x[k] for x in lag],1e6)
    lat['lookup_only_us']=stats([x['lookup_only_ns'] for x in lag],1e3)
    for k in (True,False):
        lat['direct_first_delta_ms' if k else 'lookup_first_delta_ms']=stats([x['delta_ns'] for x in lag if x['direct_first']==k],1e6)
    lat['lifecycle']={s:dict(pid=r['pid'],store_open_ms=r['store_open_ns']/1e6,model_open_s=r['model_open_ns']/1e9) for s,r in life.items()}
    save_json(OUT/'latency.json',lat)
    print(json.dumps(routing))
if __name__=='__main__':main()
