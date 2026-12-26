"""Independently verify Step 16 full-response timings, route execution and frozen numerical oracles."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
REF = Path('/private/tmp/nnjava-step14-4k/session/run/pair-1')
ROLES = ('q','o','d4','d6')
POSITIONS = set(range(4095,4224))
N = 128

def require(ok, what):
    if not ok: raise ValueError(what)
def rows(p):
    with p.open() as f: return list(csv.DictReader(f))
def ucfg(bits):
    return 'cfg_'+'_'.join(str(bits.get(k,0)) for k in ROLES)
def put(p,data):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,data[0],lineterminator='\n');w.writeheader();w.writerows(data)
def digest(p):
    require(p.stat().st_size==128256*4, f'incomplete logit vector {p}')
    return hashlib.sha256(p.read_bytes()).hexdigest()
def near(x,y):
    return math.isclose(float(x),float(y),rel_tol=1.e-10,abs_tol=1e-11)
def gate(n):
    return n>0

def verify_phase(folder, choices, reference, output):
    name=folder.name;stock=ucfg({});enabled={k:max(arm.get(k,0) for arm in choices.values()) for k in ROLES}
    cfgs={'stock':stock,**{n:ucfg(g) for n,g in choices.items()},'llama':'native'}
    arms=set(cfgs)
    trials=rows(folder/'trials.csv');tokens=rows(folder/'tokens.csv')
    sums=defaultdict(dict);elapsed={};order={};first={};unaccounted=[]
    for r in tokens:
        key=(int(r['pair']),int(r['block']),r['arm']);i=int(r['offset']);ns=int(r['wall_ns'])
        require(ns>0 and i not in sums[key], f'{name} invalid token record {r}');sums[key][i]=ns
    for r in trials:
        key=(int(r['pair']),int(r['block']),r['arm']); arm=key[-1];total=int(r['total_ns'])
        require(key not in elapsed and arm in arms and r['route']==cfgs[arm], f'{name} bad trajectory key {r}')
        require(set(sums[key])==set(range(128)), f'{name} continuation offsets {key}')
        body=sum(sums[key].values());require(total>=body>0, f'{name} negative enclosing wall time {key}')
        elapsed[key]=total;order[key]=int(r['order']);first[key]=sums[key][0]
        require(near(total/(128*1e6),r['ms_token']) and near(first[key]/1e6,r['first_ms']),f'{name} derived trial values {key}')
        unaccounted.append((total-body)/(128*1e6))
    require(set(elapsed)==set(sums)=={(p,b,a) for p in [1,2] for b in range(1,5) for a in arms},f'{name} trajectory completeness')
    for b in range(1,5):
        a=[sorted(arms,key=lambda x:order[p,b,x]) for p in [1,2]]
        require(a[0]==a[1][::-1],f'{name} expected reversed process order at block {b}')
        for p in [1,2]:require({order[p,b,x] for x in arms}==set(range(1,len(arms)+1)),f'{name} order coverage')
    numerical=[];prefill=[];prefill_hashes=set()
    archived_native={(int(r['pair']),int(r['position'])):r for r in rows(folder/'native-hashes.csv')}
    require(len(rows(folder/'native-hashes.csv'))==len(archived_native)==258,f'{name} native capture count')
    for p in [1,2]:
        pd=folder/f'pair-{p}';ds=pd/'java'
        hrows=rows(ds/'hashes.csv');seen=set()
        for r in hrows:
            key=(r['route'],int(r['position']))
            require(key not in seen and r['matched']=='true' and r['sha256']==r['original_sha256']==reference['nnjava'][key[1]],f'{name} Java hash {key}')
            seen.add(key)
        require(seen=={(cfg,i) for arm,cfg in cfgs.items() if arm!='llama' for i in POSITIONS},f'{name} Java position/arm coverage')
        for i in POSITIONS:
            nrow=archived_native[p,i]
            v=digest(pd/'llama'/f'logits-{i}.f32')
            require(nrow['match']=='True' and nrow['sha256']==nrow['expected']==v==reference['llama'][i],f'{name} native vector {p} {i}')
        route_counts={}
        for line in (ds/'routes.txt').read_text().splitlines():
            m=re.fullmatch(r'(cfg_\d_\d_\d_\d) (\[[0-9, ]+\]) exact=true',line)
            require(m and m[1] not in route_counts, f'{name} invalid route ledger {line}')
            receipt=json.loads(m[2]);bits=[int(s) for s in m[1].split('_')[1:]]
            expected=[on*stride*N for on,stride in zip(map(gate,bits),[32,32,16,16])]
            require(receipt==expected, f'{name} invalid route counts {m[1]} {receipt}')
            route_counts[m[1]]=receipt
        require(set(route_counts)=={cfgs[x] for x in arms if x!='llama'},f'{name} route coverage')
        pr=rows(ds/'prefill.csv')
        expected=[stock,ucfg(enabled),ucfg(enabled),stock];expected=expected if p==1 else [ucfg(enabled),stock,stock,ucfg(enabled)]
        require([r['route'] for r in pr]==expected and [int(r['order']) for r in pr]==[1,2,3,4], f'{name} 512-token prefill control order')
        require(all(int(r['dispatches'])==0 and int(r['ns'])>0 and re.fullmatch(r'[a-f0-9]{64}',r['sha256']) for r in pr),f'{name} prefill control')
        prefill_hashes.update(r['sha256'] for r in pr)
        t={k:mean(int(r['ns'])/1e6 for r in pr if r['route']==k) for k in set(expected)}
        prefill.append(dict(phase=name,pair=p,stock_ms=t[stock],all_enabled_ms=t[ucfg(enabled)],
                            candidate_over_stock=t[ucfg(enabled)]/t[stock],candidate_dispatches=0,sha256=pr[0]['sha256']))
        numerical.append(dict(phase=name,pair=p,java_routes=len(route_counts),java_prefix_checks=len(route_counts),
                              java_new_decode_vectors=128*len(route_counts),native_vectors=129,verified_route_counts=route_counts))
    require(len(prefill_hashes)==1,f'{name} cross-process 512-token hash')
    computed=[]
    published=rows(folder/'summary.csv');require(len(published)==len(choices),f'{name} summary count')
    for arm in choices:
        raw=[]
        reported=rows(folder/f'{arm}-blocks.csv')
        require(len(reported)==8 and {(int(r['pair']),int(r['block'])) for r in reported}=={(p,b) for p in [1,2] for b in range(1,5)}, f'{name} missing comparison blocks')
        for p in [1,2]:
            for b in range(1,5):
                sk=(p,b,'stock');ck=(p,b,arm);nk=(p,b,'llama')
                ss,cs,nat=[elapsed[k]/128e6 for k in (sk,ck,nk)]
                diff=(elapsed[sk]-elapsed[ck])/128e6
                ob=next(r for r in reported if int(r['pair'])==p and int(r['block'])==b)
                require(ob['arm']==arm and int(ob['stock_order'])==order[sk] and int(ob['candidate_order'])==order[ck] and all(near(x,ob[y]) for x,y in [(ss,'stock_ms'),(cs,'candidate_ms'),(nat,'native_ms'),(diff,'saved_ms')]),f'{name} derived block {p} {b} {arm}')
                raw.append(dict(pair=p,stock_first=order[sk]<order[ck],saved=diff,stock=ss,cand=cs,native=nat,
                                first_stock=first[sk]/1e6,first_cand=first[ck]/1e6))
        ds=[r['saved'] for r in raw];gains=[mean(r['saved'] for r in raw if r['pair']==p) for p in [1,2]]
        wins=sum(d>0 for d in ds); passed=wins>=7 and min(gains)>0
        d=dict(phase=name,arm=arm,route=cfgs[arm],blocks=8,wins=wins,passed=passed,pair1_ms=gains[0],pair2_ms=gains[1],mean_saved_ms=mean(ds),median_saved_ms=median(ds),
               stock_first_ms=mean(r['saved'] for r in raw if r['stock_first']),candidate_first_ms=mean(r['saved'] for r in raw if not r['stock_first']),
               stock_ms=mean(r['stock'] for r in raw),candidate_ms=mean(r['cand'] for r in raw),native_ms=mean(r['native'] for r in raw))
        rep=next(r for r in published if r['arm']==arm)
        require(rep['passed']==str(passed) and rep['route']==d['route'] and all(near(rep[k],d[k]) for k in d if k not in ('phase','arm','route','passed')),f'{name} published summary disagrees {arm}')
        computed.append({**d,'stock_tok_s':1000/d['stock_ms'],'candidate_tok_s':1000/d['candidate_ms'],'native_tok_s':1000/d['native_ms'],'first_stock_ms':mean(r['first_stock'] for r in raw),'first_candidate_ms':mean(r['first_cand'] for r in raw)})
    return computed,prefill,numerical,dict(phase=name,measured_trajectories=len(trials),measured_token_timings=len(tokens),mean_outer_over_token_sum_ms_per_token=mean(unaccounted))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',type=Path,default=HERE.parent/'results');ap.add_argument('--oracle',type=Path,default=REF)
    ap.add_argument('--individual-only',action='store_true',help='Validate individual phase before combined completes')
    args=ap.parse_args();folder=args.results.resolve();sel=json.loads((folder/'screen/selected.json').read_text())
    all_selected={k:{k:v} for k,v in sel.items() if v}
    reference={engine:{i:digest(args.oracle/engine/f'logits-{i}.f32') for i in POSITIONS} for engine in ['nnjava','llama']}
    dst=folder/('individual-audit' if args.individual_only else 'full-audit');dst.mkdir(exist_ok=True)
    decisions=[];prefill=[];numerical=[];counts=[]
    def phase(name,choices):
        c,p,n,z=verify_phase(folder/name,choices,reference,dst);decisions.extend(c);prefill.extend(p);numerical.extend(n);counts.append(z)
        return {x['arm']:choices[x['arm']] for x in c if x['passed']}
    if all_selected:
        passing=phase('individual',all_selected)
        if not args.individual_only:
            if len(passing)>1:phase('combined',{'combined':{k:v for g in passing.values() for k,v in g.items()}})
            else:require(not (folder/'combined').exists(),'unexpected combination phase')
    if not args.individual_only:
        completed=json.loads((folder/'completed.json').read_text());require(completed['screen']==sel and completed['status']=='complete','completion receipt')
    if not args.individual_only and (folder/'family-complete.json').is_file():
        receipt=json.loads((folder/'family-complete.json').read_text())
        require(receipt['status']=='complete','family completion')
        down={'d4':sel['d4'],'d6':sel['d6']}
        if (folder/'down-family').exists():
            passed=phase('down-family',{'down-family':down})
            require(bool(passed)==receipt['down_family_passed'],'family gate mismatch')
        if (folder/'family-plus-square').exists():
            square={r['arm']:sel[r['arm']] for r in decisions if r['phase']=='individual' and r['arm'] in ('q','o') and r['passed']}
            require(square and receipt['down_family_passed'], 'unqualified combination')
            phase('family-plus-square',{'family-plus-square':{**square,**down}})
    if prefill:require(len({r['sha256'] for r in prefill})==1,'cross-phase 512-token prefix hash')
    if decisions:put(dst/'decisions.csv',decisions)
    if prefill:put(dst/'prefill.csv',prefill)
    result=dict(status='PASS',phase_counts=counts,numerical_routes=numerical,full_129_oracle_vectors_per_engine=True,
                prefill_control='All route-enabled 512-token prefills equal stock and execute zero candidate dispatches. Prefix at position 4095 was generated once per resident process and reused for its per-route ledger.',
                accepted=[{'phase':r['phase'],'arm':r['arm']} for r in decisions if r['passed']])
    (dst/'verified.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
