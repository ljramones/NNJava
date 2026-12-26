"""Validate both process pairs, score residency effects and correlate JVM pauses on the call clock."""
import argparse
from pathlib import Path
import csv,json,re,sys
from statistics import mean, median
from collections import defaultdict

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'step13-context'))
from run import FIX,existing,csvrows
from score import logits,metrics

BUCKETS={'call1':(0,1),'calls2to64':(1,64),'calls65to128':(64,128),'call65':(64,65),'full':(0,128)}
def dump(p,x):
    p.write_text(json.dumps(x,indent=2)+'\n')
def summarize_calls(z):
    return {name:mean(z[a:b]) for name,(a,b) in BUCKETS.items()}
def summary13(previous,out):
    rows=existing(previous/'steps.csv')
    trajectories={(int(r['block']),r['treatment']):int(r['total_ns']) for r in existing(previous/'trajectories.csv')}
    summary=[]
    for code in 'AB':
        for b in range(1,9):
            z=[int(x['wall_ns'])/1e6 for x in rows if x['treatment']==code and int(x['block'])==b]
            assert len(z)==128
            parts=summarize_calls(z);parts['full']=trajectories[b,code]/128e6
            summary.append(dict(block=b,engine='nnjava' if code=='A' else 'llama',**parts))
    out.mkdir(parents=True,exist_ok=True)
    csvrows(out/'step13-halves.csv',summary)
    return summary
def span(a,b,c,d):
    return max(0,min(b,d)-max(a,c))
def pauses(path):
    result=[]
    for line in path.read_text().splitlines():
        match=re.search(r'^\[(\d+)ns\].*\[safepoint\s*\] Safepoint "([^"]+)".*Total: (\d+) ns',line)
        if match:
            end,reason,total=match.groups()
            result.append((int(end)-int(total),int(end),reason))
    return result
def score(src,out,previous):
    out.mkdir(parents=True,exist_ok=True)
    assert json.loads((src/'completed.json').read_text())['status']=='PASS'
    prior=summary13(previous,out);ids=[int(x['input_token']) for x in existing(FIX/'tokens-4096.csv')]
    allcalls=existing(src/'steps.csv');trials=existing(src/'trials.csv')
    index=defaultdict(list)
    for r in allcalls:
        index[int(r['pair']),r['engine'],int(r['engine_trial'])].append(r)
    dense=[];pause_rows=[];phase_rows=[];gate_rows=[];reproduce={};role_summary=[]
    for pair,order in [(1,['nnjava','llama']),(2,['llama','nnjava'])]:
        base=src/f'pair-{pair}'
        assert json.loads((base/'completed.json').read_text())['status']=='PASS'
        accuracy=existing(base/'agreement.csv')
        assert len(accuracy)==129 and all(int(r['position'])==4095+i for i,r in enumerate(accuracy))
        for r in accuracy:
            i=int(r['position'])
            if pair==1:reproduce[i]=r['nnjava_digest'],r['llama_digest']
            assert reproduce[i]==(r['nnjava_digest'],r['llama_digest'])
            assert r['step13_reproduced']=='True' and r['fresh_pair_reproduced']=='True'
            for eng in ('nnjava','llama'):
                import hashlib
                assert hashlib.sha256((base/eng/f'logits-{i}.f32').read_bytes()).hexdigest()==r[eng+'_digest']
            gate_rows.append(dict(pair=pair,**r))
        ordinary=[r for r in trials if int(r['pair'])==pair and int(r['block']) in range(1,7)]
        expected=[(b,engine,i,'switch' if i==1 else 'idle' if i==5 else 'consecutive') for b,engine in enumerate(order*3,1) for i in range(1,6)]
        assert [(int(r['block']),r['engine'],int(r['repetition']),r['role']) for r in ordinary]==expected
        # Java preserves actual entry/return on each call. Its GC log clock is System.nanoTime on this VM.
        jlogs=base/'nnjava';gc=pauses(jlogs/'gc-safepoint.log')
        timestamps=defaultdict(list)
        for r in existing(jlogs/'java-timestamps.csv'):
            timestamps[int(r['trial'])].append(r)
        for t in [r for r in trials if int(r['pair'])==pair]:
            e=t['engine'];tid=int(t['engine_trial']);block=int(t['block']);k=pair,e,tid
            calls=index[k]
            assert len(calls)==128 and [int(r['offset']) for r in calls]==list(range(128))
            assert all((int(r['position']),int(r['input_id']))==(4096+i,ids[4096+i]) for i,r in enumerate(calls))
            wall=[int(r['wall_ns']) for r in calls];total=int(t['trajectory_ns']);assert min(wall)>0 and total>=sum(wall)
            z=summarize_calls([n/1e6 for n in wall]);z['full']=total/128e6
            dense.append(dict(pair=pair,block=block,engine=e,role=t['role'],rep=int(t['repetition']),trial=tid,
                              since_last_engine_ms=float(t['same_engine_idle_ns'])/1e6 if t['same_engine_idle_ns'] else '',
                              **z))
            if e!='nnjava':continue
            jt=timestamps[tid];assert len(jt)==128
            for i,r in enumerate(jt):
                lo,hi=int(r['call_start_ns']),int(r['call_end_ns'])
                assert hi-lo==wall[i] and int(r['offset'])==i
                hits=[(span(lo,hi,a,b),reason) for a,b,reason in gc if span(lo,hi,a,b)]
                pause_rows.append(dict(pair=pair,role=t['role'],trial=tid,offset=i,call_ms=(hi-lo)/1e6,
                                       safepoint_ms=sum(n for n,why in hits)/1e6,reasons=' | '.join(why for n,why in hits)))
                if t['request']!='diagnostic':continue
                names=['append_ns','encoder_ns','reserve_end_ns','submit_start_ns','submit_end_ns','await_end_ns','copy_end_ns','close_end_ns']
                ticks=[lo]+[int(r[n]) for n in names]+[hi]
                assert ticks==sorted(ticks)
                spans=[(b-a)/1e6 for a,b in zip(ticks,ticks[1:])]
                seg=['public_entry_ms','inputs_ms','reserve_ms','encode_ms','submit_ms','await_ms','readback_ms','close_ms','public_return_ms']
                phase_rows.append(dict(pair=pair,role=t['role'],trial=tid,offset=i,wall_ms=wall[i]/1e6,gpu_ms=int(r['gpu_ns'])/1e6,**dict(zip(seg,spans))))
    assert len([r for r in dense if 1<=r['block']<=6])==60
    allroles=[('switch','switch'),('consecutive','repeat'),('idle','idle')]
    for backend in ('nnjava','llama'):
        for tag,group in allroles:
            rs=[r for r in dense if r['engine']==backend and r['role']==tag]
            assert len(rs)==(18 if tag=='consecutive' else 6)
            for part in BUCKETS:
                vals=[r[part] for r in rs]
                role_summary.append(dict(engine=backend,role=tag,window=part,n=len(vals),mean_ms=mean(vals),median_ms=median(vals),min_ms=min(vals),max_ms=max(vals),tok_s=1000/mean(vals)))
    csvrows(out/'trial-halves.csv',dense);csvrows(out/'role-summary.csv',role_summary);csvrows(out/'gc-overlaps.csv',pause_rows)
    csvrows(out/'diagnostic-phases.csv',phase_rows);csvrows(out/'agreement.csv',gate_rows)
    phases=[]
    for tag in ['diagnostic-switch','diagnostic-consecutive','diagnostic-idle']:
        for part,(a,b) in BUCKETS.items():
            rs=[x for x in phase_rows if x['role']==tag and a<=x['offset']<b]
            phases.append(dict(role=tag,window=part,n=len(rs),**{name:mean(y[name] for y in rs) for name in rs[0] if name.endswith('_ms')}))
    csvrows(out/'phase-summary.csv',phases)
    table={(x['engine'],x['role'],x['window']):x for x in role_summary}
    a=[r for r in gate_rows if r['pair']==1]
    report=['# Repeated 4K decode on the real checkpoint','',
            'Both engines returned full-vocabulary FP32 logits for the same teacher-forced 128-token trajectory. Each engine and depth retained its own 4,096-token prefix. The second independent process pair reversed engine order. Six blocks per engine are the replication units.','',
            '| Prior work on the GPU | Engine | Call 1, ms | Calls 2–64, ms/token | Calls 65–128, ms/token | Complete tok/s | NNJava share |',
            '|---|---|---:|---:|---:|---:|---:|']
    for role,label in allroles:
        for engine in ('nnjava','llama'):
            f=lambda w:table[engine,role,w]
            share=(100*table['nnjava',role,'full']['tok_s']/table['llama',role,'full']['tok_s'])
            report.append(f"| {label} | {engine} | {f('call1')['mean_ms']:.3f} | {f('calls2to64')['mean_ms']:.3f} | {f('calls65to128')['mean_ms']:.3f} | {f('full')['tok_s']:.2f} | "+(f'{share:.1f}%' if engine=='nnjava' else '')+' |')
    report+=['','The switch row follows a recent trajectory from the other engine. Repeat combines the next three immediate requests on the same engine. Idle is a same-engine request after eight seconds with the GPU idle. The full wall time covers the 128 real decode calls.','',
             f"Both fresh process pairs reproduced all 129 complete output vectors from each engine. All five retained Step 13 positions reproduced the stored hashes. Across 129 distinct positions the cross-engine numerical limits held on {sum(x['verdict']=='PASS' for x in a)}/129. The top token agreed on {sum(int(x['top1_agrees']) for x in a)}/129. Worst KL was {max(float(x['kl_ref_candidate_nats']) for x in a):.6g} nats.",'']
    for kind in ['switch','consecutive','idle']:
        r=[x for x in pause_rows if x['role']==kind and x['offset']==0]
        report.append(f"On the first NNJava call after {kind}, {sum(x['safepoint_ms']>0 for x in r)}/{len(r)} calls overlapped a JVM safepoint. Total overlap was {sum(x['safepoint_ms'] for x in r):.3f} ms across those calls.")
    report+=['','## JVM phase diagnostics','','The observation hooks were enabled after ordinary measurement in each process. Phase wall times use the same monotonic clock as the call. GPU span overlaps the blocking wait.','',
             '| Condition | Window | Full call ms | GPU span ms | Encoding ms | Submit ms | Wait ms | Readback ms |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for x in phases:
        if x['window']=='full':continue
        report.append(f"| {x['role']} | {x['window']} | {x['wall_ms']:.3f} | {x['gpu_ms']:.3f} | {x['encode_ms']:.3f} | {x['submit_ms']:.3f} | {x['await_ms']:.3f} | {x['readback_ms']:.3f} |")
    report+=['','[Per-trajectory halves](trial-halves.csv) · [Per-role results](role-summary.csv) · [GC correlations](gc-overlaps.csv) · [Phase spans](phase-summary.csv) · [Frozen logit checks](agreement.csv)','']
    (out/'report.md').write_text('\n'.join(report));dump(out/'verified.json',dict(pairs=2,ordinary_trajectories=60,ordinary_calls=7680,frozen_positions=5,all_positions=129,verified='PASS'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--src',type=Path,default=Path('/private/tmp/nnjava-step14-4k/session/run'));p.add_argument('--out',type=Path,default=Path('/private/tmp/nnjava-step14-4k/session/review'));p.add_argument('--step13',type=Path,default=Path('/private/tmp/step13-20261128/context/run'));p.add_argument('--baseline-only',action='store_true');a=p.parse_args()
    if a.baseline_only:summary13(a.step13,a.out)
    else:score(a.src,a.out,a.step13)
