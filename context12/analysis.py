"""Verify and compare the two ordinary advancing-token grids; keep instrumented stage times diagnostic."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

ENGINES=('nnjava','llama')
depths=(4096,32768)
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def analyze(folder,depth):
    gate=read(folder/'logit-agreement.csv')
    assert len(gate)==5 and all(x['verdict']=='PASS' for x in gate)
    pairs=read(folder/'pairs.csv');steps=read(folder/'steps.csv')
    expected=[(i+1,j,a) for i,pair in enumerate([ENGINES,ENGINES[::-1],ENGINES[::-1],ENGINES]) for j,a in enumerate(pair)]
    assert [(int(x['pair']),int(x['order']),x['engine']) for x in pairs]==expected and len(steps)==8*128
    result={}
    for name in ENGINES:
        complete=[int(r['total_ns']) for r in pairs if r['engine']==name]
        raw=[r for r in steps if r['engine']==name]
        for i,total in enumerate(complete):
            part=raw[i*128:(i+1)*128]
            assert [int(x['position']) for x in part]==list(range(depth,depth+128))
            assert total>=sum(int(x['wall_ns']) for x in part)>0
        result[name]={'tok_s':512e9/sum(complete),'ms_token':sum(complete)/512e6,'paired_ms_token':[v/128e6 for v in complete]}
        if name=='nnjava':result[name]['mean_gpu_ms']=mean(int(r['gpu_ns'])/1e6 for r in raw)
    s=defaultdict(lambda:defaultdict(int))
    for row in read(folder/'nnjava/trace.csv'):
        name=row['stage'];pre=name.split('/')[0]
        k={'Q4K':'layer Q4K products','Q6K':'layer Q6K products','attention-kv':'attention and KV','vocabulary':'vocabulary'}.get(pre,pre)
        s[int(row['position'])][k]+=int(row['dispatch_sum_ns'])
    assert set(s)=={depth,depth+63,depth+64,depth+127}
    common=set.intersection(*(set(x) for x in s.values()))
    assert {'attention and KV','layer Q4K products','layer Q6K products','vocabulary'}<=common,common
    controls=read(folder/'nnjava-trace-controls.csv')
    assert len(controls)==12 and [r['request'] for r in controls]==['bench']*4+['trace']*4+['bench']*4
    ratios=[int(controls[4+i]['wall_ns'])/mean(int(controls[j+i]['wall_ns']) for j in (0,8)) for i in range(4)]
    result.update(stage_ms={k:mean(x[k] for x in s.values())/1e6 for k in sorted(common)},
        trace_control_ratio=ratios,checked_positions=[int(r['position']) for r in gate],top1_agreements=sum(int(r['top1_agrees']) for r in gate),
        worst_kl=max(float(r['kl_ref_candidate_nats']) for r in gate),worst_rms=max(float(r['rms_logits']) for r in gate))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('short',type=Path);p.add_argument('long',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    d4=analyze(a.short,4096);d32=analyze(a.long,32768)
    delta={e:d32[e]['ms_token']-d4[e]['ms_token'] for e in ENGINES}
    data={'4k':d4,'32k':d32,'delta_ms_per_token':delta,'delta_stage_ms':{k:d32['stage_ms'][k]-v for k,v in d4['stage_ms'].items()}}
    a.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
