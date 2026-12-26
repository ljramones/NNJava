"""Verify the actual prompts, provenance, generated tokens, pairing and historical outputs."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import struct
from statistics import median,quantiles

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(line) for line in path.read_text().splitlines()]
def digest(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def digest_tokens(seq):return hashlib.sha256(struct.pack('<'+'i'*len(seq),*seq)).hexdigest()
def write(path,v):path.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sheet(path,items):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n');w.writeheader();w.writerows(items)
def stats(ns,scale):
    a=[v/scale for v in ns];q=quantiles(a,n=10,method='inclusive')
    return dict(n=len(a),median=median(a),p10=q[0],p90=q[-1])
def main():
    C=ROOT/'control';A=ROOT/'audit'
    catalog={(r['arm'],r['case_key']):r for r in rows(C/'prompt-catalog.jsonl')}
    both=defaultdict(dict);verified=[];lat=[];sessions=set()
    for phase in ('initial','reopened'):
        items=rows(ROOT/'runs'/phase/'answers.jsonl')
        for r in items:
            key=r['case_key'];arm=r['arm']
            assert arm not in both[key] and (arm,key) in catalog
            both[key][arm]=r
            c=catalog[arm,key];emitted=r['emitted_ids']
            assert r['requested_id']==r['returned_id']==c['record_id']
            assert c['revision']==r['revision'] and r['source_sha256']==c['source_sha256']
            assert c['stage']==r['stage'] and digest(c['question'])==r['question_sha256']
            assert c['prompt']==r['rendered_prompt'] and c['prompt_ids']==r['prompt_ids']
            assert digest(c['prompt'])==r['rendered_sha256'] and digest_tokens(c['prompt_ids'])==r['prompt_sha256']
            assert r['generator_calls']==r['sessions']==r['prefills']==1 and 1<=len(emitted)<=32 and r['decodes']==len(emitted)-1
            stops={128001,128008,128009}
            assert not (set(emitted[:-1]) & stops)
            assert (r['stop']=='eog' and emitted[-1] in stops) or (r['stop']=='cap' and len(emitted)==32 and emitted[-1] not in stops)
            assert 0<r['lookup_ns']<=r['ttft_ns']<=r['end_to_end_ns']
            assert (phase,r['index']) not in sessions
            sessions.add((phase,r['index']))
    assert len(sessions)==len(catalog)==544 and len(both)==272
    for key,pair in both.items():
        assert set(pair)=={'baseline','candidate'}
        b,c=pair['baseline'],pair['candidate']
        assert abs(b['index']-c['index'])==1 and {b['slot'],c['slot']}=={0,1}
        assert b['question_sha256']==c['question_sha256'] and b['source_sha256']==c['source_sha256']
        fresh=key.split('-')[-3].startswith('f')
        row=dict(key=key,stage=b['stage'],fresh=fresh,view=key.rsplit('-',1)[1],baseline_first=b['slot']==0)
        for dest,src in [('first','ttft_ns'),('complete','end_to_end_ns')]:
            row[dest+'_baseline_ns']=b[src];row[dest+'_candidate_ns']=c[src];row[dest+'_diff_ns']=c[src]-b[src]
        for dest,src in [('prompt','prompt_ids'),('output','emitted_ids')]:
            row[dest+'_baseline_tokens']=len(b[src]);row[dest+'_candidate_tokens']=len(c[src])
        lat.append(row)
    for a in rows(ROOT/'data/anchors.jsonl'):
        key=a.get('case_key',a.get('example_key'));b=both[key]['baseline']
        checks={k:b[k]==a[k] for k in ('prompt_ids','emitted_ids','stop','generated')}
        verified.append(dict(case_key=key,**checks,ok=all(checks.values())))
    assert len(verified)==len({r['case_key'] for r in verified})==96
    sheet(A/'historical-replay.csv',verified)
    sheet(A/'latency-pairs.csv',lat)
    groups={'fresh':[r for r in lat if r['fresh']],'all':lat}
    groups.update({name:[r for r in groups['fresh'] if r['baseline_first']==cond] for name,cond in [('fresh_baseline_first',True),('fresh_candidate_first',False)]})
    groups.update({s:[r for r in lat if not r['fresh'] and r['stage']==s] for s in ('v1','live','reopened')})
    assert len(groups['fresh'])==80
    costs={}
    for group,rs in groups.items():
        metric={k:stats([r[k] for r in rs],1e6 if k.endswith('_ns') else 1) for k in lat[0] if k.endswith(('_ns','_tokens'))}
        costs[group]=metric
    write(A/'costs.json',costs)
    write(A/'integrity.json',dict(separate_answers=len(catalog),paired_cases=len(both),historical_identical=sum(r['ok'] for r in verified),
          historical_count=len(verified),fresh_pairs=len(groups['fresh']),baseline_first_fresh=len(groups['fresh_baseline_first']),
          candidate_first_fresh=len(groups['fresh_candidate_first']),stops=dict(Counter(r['stop'] for p in both.values() for r in p.values()))))
if __name__=='__main__':main()
