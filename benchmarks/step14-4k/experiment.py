"""Run the frozen two-process-pair 4K residency comparison under an inherited exclusive GPU lock."""
import argparse
from contextlib import ExitStack
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'step13-context'
sys.path.insert(0,str(PREV))
from run import Engine,MODEL,FIX,sha,csvrows,existing
from score import logits,metrics

BASE=Path('/private/tmp/nnjava-step14-4k/session')
def utc():
    return datetime.now(timezone.utc).isoformat()
def dump(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')
def log(out,msg):
    print(utc(),msg,flush=True)
    with (out/'events.txt').open('a') as f:f.write(utc()+' '+msg+'\n')

def capture(pairdir,prior,reference):
    checked=[]
    for position in range(4095,4224):
        filename=f'logits-{position}.f32'
        native,lh=logits(pairdir/'llama'/filename)
        java,jh=logits(pairdir/'nnjava'/filename)
        numeric=metrics(native,java)
        old=prior.get(position)
        row=dict(position=position,llama_digest=lh,nnjava_digest=jh,
                 step13=old is not None,
                 step13_reproduced=not old or (lh==old['llama_sha256'] and jh==old['nnjava_sha256']),
                 fresh_pair_reproduced=not reference or (lh==reference[position]['llama_digest'] and jh==reference[position]['nnjava_digest']),
                 **numeric)
        checked.append(row)
    csvrows(pairdir/'agreement.csv',checked)
    if any(not r['step13_reproduced'] or not r['fresh_pair_reproduced'] or (r['step13'] and r['verdict']!='PASS') for r in checked):
        raise ValueError('Predeclared numerical gate failed')
    if any(r['ref_finite']!=128256 or r['candidate_finite']!=128256 for r in checked):
        raise ValueError('Nonfinite output')
    return {r['position']:r for r in checked}

def experiment(out,build,model,fd):
    out.mkdir(parents=True,exist_ok=False)
    info=json.loads((build/'build.json').read_text());oracle=json.loads((FIX/'source.json').read_text())
    inputs=[(model,oracle['checkpoint_sha256']),(FIX/'tokens-4096.csv',oracle['tokens.csv_sha256']),
            (Path('/opt/homebrew/opt/llama.cpp/lib/libllama.dylib'),oracle['libllama.dylib_sha256']),
            (Path('/opt/homebrew/opt/ggml/libexec/libggml-metal.so'),oracle['libggml-metal.so_sha256']),
            (build/'native',info['native_sha256'])]
    for p,d in inputs:
        if sha(p)!=d:raise ValueError('Digest mismatch '+str(p))
    meta=dict(build=info,utc=utc(),inputs={str(p):d for p,d in inputs},protocol_sha256=sha(HERE/'protocol.md'),
              revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),
              pmset=subprocess.check_output(['pmset','-g','custom'],text=True),hw=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip())
    dump(out/'environment.json',meta)
    prior={int(r['position']):r for r in existing(FIX/'prior-4096.csv')}
    ids=[int(r['input_token']) for r in existing(FIX/'tokens-4096.csv')]
    reference=None;trials=[];calls=[];conditions=[]
    thermal=Path('/private/tmp/step13-20261128/context/build/thermal')
    def condition(pair,block):
        conditions.append(dict(pair=pair,block=block,time=utc(),thermal=subprocess.check_output([thermal],text=True).strip(),swap=subprocess.check_output(['sysctl','-n','vm.swapusage'],text=True).strip()))
        csvrows(out/'conditions.csv',conditions)
    for pair,order in enumerate([('nnjava','llama'),('llama','nnjava')],1):
        pd=out/f'pair-{pair}';pd.mkdir();engines={};counts={k:0 for k in order};end={};last=None
        with ExitStack() as stack:
            def run(name,request,block,kind,rep):
                nonlocal last
                since=time.monotonic_ns();date=utc();previous=last;gap=since-end[name] if name in end else None
                x=engines[name].run(request)
                ended=time.monotonic_ns();counts[name]+=1;last=name;end[name]=ended
                rec=dict(pair=pair,block=block,role=kind,repetition=rep,engine=name,engine_trial=counts[name],request=request,
                         previous_engine=previous or '',same_engine_idle_ns=gap if gap is not None else '',start=date,end=utc(),trajectory_ns=x[0])
                trials.append(rec)
                for i,v in enumerate(x[1:]):
                    calls.append(dict(pair=pair,block=block,role=kind,repetition=rep,engine=name,engine_trial=counts[name],offset=i,position=4096+i,input_id=ids[4096+i],wall_ns=v))
            for name in order:
                dest=pd/name;dest.mkdir()
                if name=='nnjava':
                    cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-javaagent:'+str(build/'agent.jar'),
                         '-Xlog:gc,safepoint:file='+str(dest/'gc-safepoint.log')+':timenanos,uptimenanos,level,tags',
                         '-cp',info['cp'],'Resident14',model,FIX/'tokens-4096.csv',dest,info['diagnostic']]
                else:cmd=[build/'native','context',model,FIX/'tokens-4096.csv',dest,4096]
                dump(dest/'command.json',list(map(str,cmd)));log(out,f'pair {pair} open {name}')
                engines[name]=Engine(stack,cmd,pd/(name+'.log'),fd)
                run(name,'capture',0,'gate',0)
                if name=='llama' and 'offloaded 33/33 layers to GPU' not in (pd/'llama.log').read_text():raise ValueError('Native GPU offload')
            reference=capture(pd,prior,reference)
            log(out,f'pair {pair} verified 129 positions')
            for name in order:run(name,'warm',0,'warm',0)
            for block,name in enumerate(order*3,1):
                condition(pair,block);log(out,f'pair {pair} ordinary block {block} {name}')
                for rep in range(1,5):run(name,'bench',block,'switch' if rep==1 else 'consecutive',rep)
                # The only intentional pause is this explicit GPU-idle control.
                time.sleep(8)
                run(name,'bench',block,'idle',5)
                csvrows(out/'trials.csv',trials);csvrows(out/'steps.csv',calls)
            log(out,f'pair {pair} ordinary complete, starting diagnostic')
            engines['nnjava'].send('activate')
            # Use a full trajectory on the other engine to introduce each return to NNJava.
            for rep in (1,2):
                run('llama','bench',7,'diagnostic-conditioning',rep)
                run('nnjava','diagnostic',7,'diagnostic-switch',rep)
                run('nnjava','diagnostic',7,'diagnostic-consecutive',rep)
                time.sleep(8)
                run('nnjava','diagnostic',7,'diagnostic-idle',rep)
            csvrows(out/'trials.csv',trials);csvrows(out/'steps.csv',calls)
        dump(pd/'completed.json',dict(status='PASS',utc=utc()))
    dump(out/'completed.json',dict(status='PASS',utc=utc(),ordinary_trajectories=60,ordinary_calls=7680))
    log(out,'complete')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=BASE/'run');p.add_argument('--build',type=Path,default=BASE/'build');p.add_argument('--model',type=Path,default=MODEL);p.add_argument('--child',action='store_true')
    a=p.parse_args();fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']);os.fstat(fd)
    if a.child:
        experiment(a.out.resolve(),a.build.resolve(),a.model,fd)
        return
    command=[sys.executable,'-B',__file__,'--child','--out',str(a.out),'--build',str(a.build),'--model',str(a.model)]
    worker=subprocess.Popen(command,start_new_session=True,pass_fds=(fd,))
    try:
        sys.exit(worker.wait(timeout=1500))
    except subprocess.TimeoutExpired:
        os.killpg(worker.pid,signal.SIGTERM)
        try:worker.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        raise
if __name__=='__main__':main()
