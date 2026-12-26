"""Validate frozen ledgers and render the matched-depth inference results."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean,median
from run import HERE,FIX,ORDER,TREATMENTS,POSITIONS

def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
def write_csv(path,rs):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,rs[0],lineterminator='\n');w.writeheader();w.writerows(rs)
def q(xs,p):
    a=sorted(xs);i=(len(a)-1)*p;j=int(i);return a[j] if j==len(a)-1 else a[j]+(i-j)*(a[j+1]-a[j])
def stats(xs):return dict(mean=mean(xs),p10=q(xs,.1),median=median(xs),p90=q(xs,.9),min=min(xs),max=max(xs),unit='ms/token')
def verify_ordinary(src):
    env=json.loads((src/'environment.json').read_text())
    assert env['order']==ORDER and env['protocol_sha256']==hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest()
    gate=rows(src/'logit-agreement.csv')
    assert len(gate)==10 and all(r['verdict']=='PASS' and all(r[z]=='True' for z in ('native_reproduced','nnjava_reproduced')) for r in gate)
    offered=[(b,s,c,*TREATMENTS[c]) for b,o in enumerate(ORDER,1) for s,c in enumerate(o,1)]
    traj=rows(src/'trajectories.csv');steps=rows(src/'steps.csv')
    assert len(offered)==len(traj)==32 and len(steps)==32*128
    ids={d:[int(r['input_token']) for r in rows(FIX/f'tokens-{d}.csv')] for d in (4096,32768)}
    durs={k:[] for k in TREATMENTS};calls=defaultdict(list)
    for j,((b,s,c,name,d),r) in enumerate(zip(offered,traj)):
        assert (int(r['block']),int(r['slot']),r['treatment'],r['engine'],int(r['depth']),int(r['tokens']))==(b,s,c,name,d,128)
        block=steps[128*j:128*(j+1)]
        assert all((int(x['block']),int(x['slot']),x['treatment'],x['engine'],int(x['depth']),int(x['position']),int(x['input_id']))==(b,s,c,name,d,d+i,ids[d][d+i]) for i,x in enumerate(block))
        ns=[int(x['wall_ns']) for x in block];total=int(r['total_ns'])
        assert min(ns)>0 and total>=sum(ns)
        durs[c].append(total/128e6);calls[c].extend(ns)
    allstats={}
    for c,xs in durs.items():
        st=stats(xs);st['tok_s']=1000/st['mean'];st['first4_ms']=mean(xs[:4]);st['last4_ms']=mean(xs[4:]);st['tokens']=1024
        st['token_p50_ms']=median(calls[c])/1e6;st['token_p90_ms']=q(calls[c],.90)/1e6;allstats[c]=st
    blockrows=[]
    for i in range(8):
        a,b,c,d=[durs[x][i] for x in 'ABCD'];blockrows.append(dict(block=i+1,order=ORDER[i],
            nn_4k_ms=a,native_4k_ms=b,nn_32k_ms=c,native_32k_ms=d,
            gap_4k_ms=a-b,gap_32k_ms=c-d,nn_depth_cost_ms=c-a,native_depth_cost_ms=d-b,additional_gap_ms=(c-d)-(a-b)))
    gaps={k:stats([r[k] for r in blockrows]) for k in ('gap_4k_ms','gap_32k_ms','nn_depth_cost_ms','native_depth_cost_ms','additional_gap_ms')}
    condition=rows(src/'conditions.csv')
    return dict(engines=allstats,contrasts=gaps,thermal_states=dict(Counter(r['thermal'] for r in condition)),
                swap_states=sorted(set(r['vm_swap'] for r in condition)),
                agreement_count=len(gate),top1_agreements=sum(int(r['top1_agrees']) for r in gate),
                worst_kl=max(float(r['kl_ref_candidate_nats']) for r in gate)),blockrows

def category(r,last_mvm):
    name=r['label']
    if name=='qgemm.skinny.q4k.fused-up-gate':return 'Q4_K fused up/gate'
    if name.startswith('qgemm.'):return 'vocabulary head' if int(r['dispatch'])==last_mvm else 'other layer projections'
    if name.startswith('attention.'):return 'attention'
    if name.startswith('kv.'):return 'KV write'
    if name.startswith('norm.'):return 'normalizations'
    return name
def verify_diagnostic(src):
    controls=rows(src/'diagnostic-controls.csv');expected=[(i,j,req,TREATMENTS[code][1],TREATMENTS[code][1]+k) for i,o in enumerate(('AC','CA'),1) for j,req in enumerate(('control','trace','control'),1) for code in o for k in POSITIONS]
    assert [(int(r['repeat']),int(r['segment']),r['request'],int(r['depth']),int(r['position'])) for r in controls]==expected
    paired=[];totals={};stage_rows=[]
    for depth in (4096,32768):
        buckets=defaultdict(list)
        for row in rows(src/f'nnjava-{depth}/trace.csv'): buckets[int(row['trial']),int(row['position'])].append(row)
        assert set(buckets)=={(i,depth+k) for i in [1,2] for k in POSITIONS}
        by_cat=defaultdict(list)
        for (i,pos),group in buckets.items():
            assert len(set(r['dispatch'] for r in group))==len(group)
            qs=[int(r['dispatch']) for r in group if r['label'].startswith('qgemm.')]
            assert max(qs)==max(int(r['dispatch']) for r in group)
            last=max(qs);sums=defaultdict(int);counts=Counter()
            for r in group:
                name=category(r,last);sums[name]+=int(r['dispatch_ns']);counts[name]+=1
            assert counts['Q4_K fused up/gate']==32 and counts['vocabulary head']==1 and counts['KV write']==32
            cr=[x for x in controls if int(x['repeat'])==i and int(x['depth'])==depth and int(x['position'])==pos]
            t=[int(r['wall_ns']) for r in cr];assert len(t)==3
            paired.append(dict(repeat=i,depth=depth,position=pos,ordinary_before_ms=t[0]/1e6,profiled_ms=t[1]/1e6,ordinary_after_ms=t[2]/1e6,
                               profiled_ratio=t[1]/mean([t[0],t[2]]),sheet_gpu_span_ms=int(group[0]['submission_ns'])/1e6))
            for name in sorted(sums):
                by_cat[name].append(sums[name]/1e6)
                stage_rows.append(dict(repeat=i,depth=depth,position=pos,category=name,dispatches=counts[name],sum_dispatch_ms=sums[name]/1e6))
        assert all(len(xs)==8 for xs in by_cat.values())
        totals[str(depth)]={name:stats(xs) for name,xs in by_cat.items()}
    return totals,paired,stage_rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    s,out=a.source.resolve(),a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    primary,blocks=verify_ordinary(s);dump(out/'ordinary.json',primary);write_csv(out/'block-contrasts.csv',blocks)
    assert json.loads((s/'completed.json').read_text())['status']=='PASS'
    diag,paired,stages=verify_diagnostic(s);dump(out/'profile-summary.json',diag);write_csv(out/'profile-controls.csv',paired);write_csv(out/'profile-stages.csv',stages)
    e=primary['engines'];c=primary['contrasts']
    report=['# Interleaved fused NNJava and llama.cpp decode at 4K and 32K','',
        'Both engines ran the same checkpoint and frozen 128-token continuation after real occupied prefixes. Logits from the ten retained positions passed the published numerical limits and reproduced the corresponding Step 12 raw bytes on both engines. Each call returned 128,256 FP32 logits. All four contexts stayed resident. One engine executed at a time. The eight blocks each contained all four treatments, balancing engine and depth across the running order. The complete 128-token trajectory includes normal Java allocation and host readback. Each engine recorded its own monotonic wall time.']
    report+=['','| Context and engine | Aggregate tok/s | Mean ms/token | Across-block p10–p90 (ms/token) | First 4 / last 4 (ms/token) |','|---|---:|---:|---:|---:|']
    for code,(name,d) in TREATMENTS.items():
        r=e[code];report.append(f"| {d:,}, {name} | {r['tok_s']:.2f} | {r['mean']:.3f} | {r['p10']:.3f}–{r['p90']:.3f} | {r['first4_ms']:.3f} / {r['last4_ms']:.3f} |")
    report+=['','| Paired difference | Mean (ms/token) | Block range (ms/token) |','|---|---:|---:|']
    for key,label in [('gap_4k_ms','NNJava minus llama.cpp at 4K'),('gap_32k_ms','NNJava minus llama.cpp at 32K'),('nn_depth_cost_ms','NNJava 32K minus 4K'),('native_depth_cost_ms','llama.cpp 32K minus 4K'),('additional_gap_ms','How much the engine gap changes from 4K to 32K')]:
        r=c[key];report.append(f"| {label} | {r['mean']:+.3f} | {r['min']:+.3f} to {r['max']:+.3f} |")
    report+=['','The block is the replication unit. The eight consecutive blocks describe variation on this machine during this run. The reported ranges are descriptive. The four treatment processes remained resident throughout the comparison. The reference readback copies into a reusable native array. The public Java entry point returns a fresh float array. [Paired contrasts](block-contrasts.csv)','',
             '## Diagnostic GPU dispatch times','',
             'Collected after ordinary timing in the same JVMs and from the same resident prefixes. Each depth had four positions traced twice. Unprofiled controls bracketed each trace and the depth order alternated. The 32 fused FFN dispatches per traced token and the byte-identical selected logits were verified. Stage sums can overlap. Only the ordinary complete trajectory is used for the throughput comparison.','','| Dispatch group | 4K mean ms | 32K mean ms | Difference ms |','|---|---:|---:|---:|']
    for group in sorted(set(diag['4096'])|set(diag['32768'])):
        x=diag['4096'].get(group,{'mean':0})['mean'];y=diag['32768'].get(group,{'mean':0})['mean']
        report.append(f'| {group} | {x:.3f} | {y:.3f} | {y-x:+.3f} |')
    report+=['']
    for depth in (4096,32768):
        rs=[r['profiled_ratio'] for r in paired if r['depth']==depth]
        report.append(f'At {depth:,}, the median profiled/ordinary wall-time ratio was {median(rs):.3f}× (range {min(rs):.3f}–{max(rs):.3f}×).')
    report+=['', 'The measured Apple machine, Java version, driver hashes, source tree, binary hashes, frozen input IDs and thermal/swap observations are preserved with the raw trajectory evidence. These are advancing supplied tokens. Generative sampling and fresh-prefix setup have different timing contracts. [Ordinary summary](ordinary.json) · [Matched trace controls](profile-controls.csv) · [Diagnostic dispatch groups](profile-stages.csv)','']
    (out/'report.md').write_text('\n'.join(report))
if __name__=='__main__':main()
