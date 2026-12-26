"""Counterbalanced, synchronized Step 37 calibration and frozen-model comparison (single GPU lease)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
from time import monotonic_ns

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
PROTOCOL_VERSION = 'step37-r1'
ADAPTERS = ROOT / 'models'
sys.path.insert(0, str(ADAPTERS))
# torch is imported only by the real inference entry; offline validation is dependency free.
torch = None

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p):
    return json.loads(p.read_text())

def put(path, obj):
    tmp=path.with_suffix('.pending')
    with tmp.open('w') as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)

def append(path, obj):
    data=(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',',':'))+'\n').encode()
    with path.open('ab') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())

def journal(path):
    """Unfinished trailing bytes cannot be mistaken for a completed timed observation."""
    if not path.exists():return []
    data=path.read_bytes()
    if data and not data.endswith(b'\n'):
        cut=data.rfind(b'\n')+1
        recovery=path.with_name(f'{path.stem}-interrupted-{monotonic_ns()}.fragment')
        recovery.write_bytes(data[cut:])
        temp=path.with_suffix('.recovering')
        temp.write_bytes(data[:cut]); temp.replace(path)
        append(RUNS/'events.jsonl',dict(at=utc(),event='trailing-journal-fragment',path=path.name,preserved=recovery.name))
        data=data[:cut]
    return [json.loads(l) for l in data.splitlines()]

def lease():
    desc=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    path=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    if not os.path.samestat(os.fstat(desc),path.stat()):
        raise RuntimeError('The DynamisGPU benchmark lease is required')
    return str(path)

def percentile90(ns):
    # Inclusive percentile: interpolate at .9 * (n-1), rounding up to nanoseconds.
    vals=sorted(ns);k=len(vals)
    if not k:raise ValueError('Empty development timings')
    pos=9*(k-1);i,r=divmod(pos,10);j=min(i+1,k-1)
    return (vals[i]*(10-r)+vals[j]*r+9)//10

def panel(path,count):
    data=[json.loads(l) for l in path.read_text().splitlines() if l]
    if len(data)!=2*count or len({x['id'] for x in data})!=len(data):
        raise ValueError('Question count or identities differ from protocol')
    for row in data:
        if set(row)!={'id','pair_id','side','family','prompt'}:raise ValueError('Inference receives only public question fields')
    pairs=defaultdict(set)
    for r in data:pairs[r['family'],r['pair_id']].add(r['side'])
    if len(pairs)!=count or any(len(s)!=2 for s in pairs.values()):
        raise ValueError('Each question pair needs exactly two members')
    return data

def schedule(records,arms):
    """Within each pair reverse arm order on its sibling; interleave families and rotate starts."""
    by_family=defaultdict(lambda:defaultdict(list))
    for r in records: by_family[r['family']][r['pair_id']].append(r)
    families=sorted(by_family)
    if len(families)!=2:raise ValueError('Expected two families')
    ordered={f:sorted(by_family[f],key=lambda p:hashlib.sha256(('step37-order:'+p).encode()).digest()) for f in families}
    sizes={len(v) for v in ordered.values()}
    if len(sizes)!=1:raise ValueError('Unbalanced task families')
    result=[]
    for i in range(next(iter(sizes))):
        for j,fam in enumerate(families if i%2==0 else families[::-1]):
            siblings=sorted(by_family[fam][ordered[fam][i]],key=lambda r:r['side'])
            idx=families.index(fam)
            if (i+idx)%2:siblings.reverse()
            first=(i+idx)%len(arms)
            cycle=arms[first:]+arms[:first]
            for side,r in enumerate(siblings):
                route=cycle if side==0 else cycle[::-1]
                for slot,arm in enumerate(route):
                    result.append((r,arm,slot))
    return result

def sync(device):
    if device=='mps':torch.mps.synchronize()

class Meter:
    def __init__(self,device):
        self.device=device
        self.tensor=0;self.driver=0
    def sample(self):
        if self.device=='mps':
            self.tensor=max(self.tensor,int(torch.mps.current_allocated_memory()))
            self.driver=max(self.driver,int(torch.mps.driver_allocated_memory()))
    def value(self):
        return dict(sampled_mps_tensor_peak_bytes=self.tensor if self.device=='mps' else None,
                    sampled_mps_driver_peak_bytes=self.driver if self.device=='mps' else None,
                    process_maxrss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024))

class Clock:
    """One query timeline spanning ordinary demand and optional revision; reviews share its origin."""
    def __init__(self,limit):
        self.limit=limit
        self.start=monotonic_ns()
        self.first_cross=None
    def mark(self):
        relative=monotonic_ns()-self.start
        if self.limit is not None and relative>=self.limit and self.first_cross is None:
            self.first_cross=relative
        return relative

def generate(adapter,device,meter,text,cap,clock,start,interrupt):
    # Prefill and all cached decoding belong to this newly rendered single-turn request.
    inputs=list(adapter.render(text))
    now=clock.mark()
    session=None
    emitted=[];times=[];stop=None
    for _ in range(cap):
        if interrupt and now>=clock.limit:
            stop='deadline';break
        if not emitted: logits,session=adapter.prefill(inputs)
        else: logits,session=adapter.decode(emitted[-1],session)
        token=int(logits.argmax().item())
        sync(device)
        now=clock.mark()
        emitted.append(token);times.append(now-start)
        meter.sample()
        if token in adapter.stop_ids:
            stop='eog';break
        del logits
        now=clock.mark()
    if stop is None:stop='cap'
    # No ordinary cache or hidden tensors may leak into a review or sibling query.
    del session
    tail=emitted[:-1] if stop=='eog' else emitted
    decoded=adapter.detokenize(tail)
    sync(device)
    now=clock.mark()
    return dict(user_text=text,prompt_ids=inputs,emitted_ids=emitted,text=decoded,stop=stop,
                ttft_ns=times[0] if times else None,token_ready_ns=times,elapsed_ns=now-start,
                finished_at_ns=now,new_cache=True)

def query(adapter,device,arm,case,slot,cap,limit,review_template):
    sync(device)
    meter=Meter(device);meter.sample()
    begin=utc()
    clock=Clock(limit)
    draft=generate(adapter,device,meter,case['prompt'],cap,clock,0,False)
    review=None;review_start=None;selected=None;cost=None
    if limit is not None:
        if draft['elapsed_ns']>limit:
            assert clock.first_cross is not None
            cost=clock.first_cross
        else:
            selected='draft' if draft['stop']=='eog' else None
            review_start=clock.mark()
            if review_start<limit:
                revised=review_template.format(question=case['prompt'],draft=draft['text'])
                review=generate(adapter,device,meter,revised,cap,clock,review_start,True)
                cost=review['finished_at_ns']
                if review['stop']=='eog' and cost<=limit:selected='review'
            else:
                cost=review_start;review_start=None
    # Archive prompt text after BOTH policy clocks stop. Determine preopened thinking only in
    # the assistant suffix, since reviews quote a draft that itself can contain reasoning tags.
    for call in (draft,review):
        if call is not None:
            rendered=adapter.detokenize(call['prompt_ids'])
            call['rendered_prompt']=rendered
            suffix=rendered.rsplit('<|im_start|>assistant',1)[-1]
            call['thinking_prefilled']=suffix.rfind('<think>')>suffix.rfind('</think>')
    out={k:case[k] for k in ('id','pair_id','family','side')}
    out.update(arm=arm,slot=slot,started_utc=begin,ended_utc=utc(),cap=cap,device=device,draft=draft,
               review=review,review_start_ns=review_start,deadline_ns=limit,equal_selected=selected,
               budget_first_cross_ns=clock.first_cross,ordinary_cost_ns=draft['elapsed_ns'],equal_cost_ns=cost,
               memory=meter.value())
    return out

def emitted_stats(data,arms):
    out={}
    for a in arms:
        rs=[r for r in data if r['arm']==a]
        times=[r['ordinary_cost_ns'] for r in rs]
        out[a]=dict(replies=len(rs),caps=sum(r['draft']['stop']=='cap' for r in rs),
                    eog=sum(r['draft']['stop']=='eog' for r in rs),p90_ns=percentile90(times),
                    total_ns=sum(times),emitted=sum(len(r['draft']['emitted_ids']) for r in rs))
    return out

def execute_panel(name,records,arms,adapters,device,cap,deadline,review,runpin):
    path=RUNS/(name+'.jsonl');todo=schedule(records,arms);existing=journal(path)
    for i,r in enumerate(existing):
        c,a,s=todo[i]
        assert (c['id'],a,s,cap,deadline,runpin)==(r['id'],r['arm'],r['slot'],r['cap'],r['deadline_ns'],r['run_pin'])
    for i,(case,arm,slot) in enumerate(todo[len(existing):],len(existing)):
        signal=dict(phase=name,index=i,total=len(todo),arm=arm,case=case['id'],cap=cap,at=utc())
        put(RUNS/'progress.json',signal)
        try:r=query(adapters[arm],device,arm,case,slot,cap,deadline,review)
        except BaseException as exc:
            append(RUNS/'events.jsonl',dict(**signal,event='incomplete-attempt',error=repr(exc)))
            raise
        r['run_pin']=runpin;r['index']=i;append(path,r);existing.append(r)
        print(f"{name} {i+1}/{len(todo)} {arm} {case['id']} {len(r['draft']['emitted_ids'])} tokens {r['ordinary_cost_ns']/1e9:.2f}s",flush=True)
    assert len(existing)==len(todo)
    return existing

def main(qualification):
    global torch
    import torch
    import adapter as model_api
    lock_path=lease();RUNS.mkdir(parents=True,exist_ok=True)
    qual=read(qualification)
    if not qual['qualified']:raise RuntimeError('No qualified common reference arm')
    device=qual['device'];dtype=qual['dtype'];arms=list(qual['arms'])
    assert device in ('mps','cpu') and bool(qual['accelerated'])==(device=='mps')
    assert len(set(arms))==len(arms) and {'loopres','qwen'}<=set(arms)
    assert set(arms)==set(model_api.available_arms())
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1' and device=='mps':
        raise RuntimeError('Comparable accelerated timing requires explicit MPS fallback disabled')
    review_path=ROOT/'data/review-template.txt';review=review_path.read_text().strip()
    dev_path=ROOT/'data/development.jsonl';dev=panel(dev_path,8)
    this=sha(Path(__file__));qualpin=sha(qualification)
    pin_doc=dict(version=PROTOCOL_VERSION,runner_sha256=this,qualification_sha256=qualpin,review_sha256=sha(review_path),dev_sha256=sha(dev_path),device=device,dtype=dtype,arms=arms)
    pin=hashlib.sha256(json.dumps(pin_doc,sort_keys=True).encode()).hexdigest()
    prev=RUNS/'evaluator-pin.json'
    if prev.exists():assert read(prev)==pin_doc
    else:put(prev,pin_doc)
    print('Loading qualified arms',arms,device,dtype,flush=True)
    startup=[]
    adapters={}
    with torch.inference_mode():
        for arm in arms:
            sync(device);t=monotonic_ns()
            adapters[arm]=model_api.load(arm,device,dtype)
            sync(device)
            startup.append(dict(arm=arm,load_ns=monotonic_ns()-t))
        for s,arm in zip(startup,arms):
            warm=query(adapters[arm],device,arm,dev[0],0,32,None,review)
            s.update(warmup_ns=warm['ordinary_cost_ns'],warmup_tokens=len(warm['draft']['emitted_ids']),memory=warm['memory'])
        append(RUNS/'events.jsonl',dict(event='resident-warm-start',at=utc(),pid=os.getpid(),lock=lock_path,arms=startup))
        caps=512
        d=execute_panel('dev-512',dev,arms,adapters,device,caps,None,review,pin)
        first=emitted_stats(d,arms)
        if any(4*x['caps']>x['replies'] for x in first.values()):
            caps=1024
            d=execute_panel('dev-1024',dev,arms,adapters,device,caps,None,review,pin)
        final=emitted_stats(d,arms)
        deadline=max(s['p90_ns'] for s in final.values()) if device=='mps' else None
        calibration=dict(run_pin=pin,cap=caps,device=device,dtype=dtype,arms=arms,deadline_ns=deadline,initial_counts=first,final_counts=final,quantile='inclusive-linear-p90-ceiled-to-nanosecond',final_ledger=f'dev-{caps}.jsonl')
        receipt=RUNS/'calibration.json'
        if receipt.exists():assert {k:v for k,v in read(receipt).items() if k!='frozen_utc'}==calibration
        else:put(receipt,dict(calibration,frozen_utc=utc()))
        print('Calibration frozen',json.dumps(calibration),flush=True)
        # No held question is opened until the common cap and deadline are durably frozen.
        held_path=ROOT/'data/sealed/held.jsonl';held=panel(held_path,48)
        assert not ({r['pair_id'] for r in dev}&{r['pair_id'] for r in held})
        result=execute_panel('test',held,arms,adapters,device,caps,deadline,review,pin)
    put(RUNS/'complete.json',dict(utc=utc(),test_rows=len(result),held_sha256=sha(held_path),test_sha256=sha(RUNS/'test.jsonl'),calibration_sha256=sha(receipt),accelerated=device=='mps'))
    put(RUNS/'progress.json',dict(phase='complete',total=len(result),at=utc()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['run']);p.add_argument('--qualification',type=Path,default=RUNS/'qualification.json')
    args=p.parse_args();main(args.qualification)
