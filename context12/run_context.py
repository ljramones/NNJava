"""Matched GPU-resident engines with serial advancing-token trials at 4K or 32K."""
import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

HERE=Path(__file__).resolve().parent
S10=HERE.parent/'step10'
sys.path.insert(0,str(S10))
from java_build import build
from run import Engine, MODEL_SHA, digest, utc
from score import logits, metrics

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--gpu',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--binary',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--depth',type=int,required=True,choices=(4096,32768))
a=p.parse_args(); pre=a.depth
lock=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']);os.fstat(lock)
ids=S10/'reference/frozen/tokens.csv' if pre==4096 else HERE/'tokens-32768.csv'
fixture=json.loads((HERE/'fixtures.json').read_text()); expected=fixture['short_sha256' if pre==4096 else 'long_sha256']
pin=json.loads((S10/'reference/frozen/source.json').read_text())
for path,sha in [(ids,expected),(a.checkpoint,MODEL_SHA),(Path('/opt/homebrew/opt/llama.cpp/lib/libllama.dylib'),pin['libllama.dylib_sha256']),(Path('/opt/homebrew/opt/ggml/libexec/libggml-metal.so'),pin['libggml-metal.so_sha256'])]:
    if digest(path)!=sha:raise ValueError(str(path)+' hash mismatch')
out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
def mark(event):
    with (out/'events.txt').open('a') as f: print(utc(),event,file=f)
    print(utc(),event,flush=True)
def write_csv(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
for name in ['nnjava','llama']:(out/name).mkdir()
metadata={'start':utc(),'depth':pre,'checkpoint_sha256':MODEL_SHA,'tokens_sha256':expected,'native_sha256':digest(a.binary),'libllama_sha256':pin['libllama.dylib_sha256'],'ggml_metal_sha256':pin['libggml-metal.so_sha256'],'gpu_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.gpu,text=True).strip(),'nnjava_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),'power':subprocess.check_output(['pmset','-g','custom'],text=True)}
(out/'run.json').write_text(json.dumps(metadata,indent=2)+'\n')
cp=build(a.gpu,out/'classes')
cmd={'llama':[a.binary,'context',a.checkpoint,ids,out/'llama',str(pre)],
     'nnjava':['java','--enable-native-access=ALL-UNNAMED','-Xmx9g','-Dnnjava.step10.allowFp16Reconstruction=true','-Dnnjava.step11.roleTracing=true','-cp',cp,'org.dynamisengine.nn.step10.ContextProbe',a.checkpoint,ids,out/'nnjava',str(pre)]}
def checkresp(values,name):
    x=list(map(int,values[2:]));need=257 if name=='nnjava' else 129
    if len(x)!=need or min(x)<=0 or x[0]<sum(x[1:129]):raise ValueError((name,len(x),x[:2]))
    return x
with ExitStack() as stack:
    engines={}
    for name in ('llama','nnjava'):
        mark('loading model and building prefix '+name)
        engines[name]=Engine(stack,cmd[name],out/(name+'.log'),lock)
        mark('prefix ready '+name)
        engines[name].command('capture')
    if 'offloaded 33/33 layers to GPU' not in (out/'llama.log').read_text():raise ValueError('native model offload')
    checks=[]
    for pos in (pre-1,pre,pre+63,pre+64,pre+127):
        ref,ref_hash=logits(out/'llama'/f'logits-{pos}.f32')
        nn,nn_hash=logits(out/'nnjava'/f'logits-{pos}.f32')
        row=metrics(ref,nn)
        row.update(position=pos,nnjava_sha256=nn_hash,llama_sha256=ref_hash)
        checks.append(row)
    write_csv('logit-agreement.csv',checks)
    if not all(x['verdict']=='PASS' for x in checks):raise ValueError('context logit gate failed')
    for name in engines:checkresp(engines[name].command('warm'),name)
    records=[];steps=[]
    for pair,names in enumerate([('nnjava','llama'),('llama','nnjava'),('llama','nnjava'),('nnjava','llama')],start=1):
        for order,name in enumerate(names):
            mark(f'pair {pair} {name}')
            x=checkresp(engines[name].command('bench'),name)
            records.append(dict(pair=pair,order=order,engine=name,total_ns=x[0],tokens=128))
            steps.extend(dict(pair=pair,order=order,engine=name,position=pre+i,wall_ns=x[i+1],gpu_ns=x[i+129] if name=='nnjava' else '') for i in range(128))
            write_csv('pairs.csv',records);write_csv('steps.csv',steps)
    mark('trace and ordinary NNJava controls')
    controls=[]
    for request in ['bench','trace','bench']:
        x=checkresp(engines['nnjava'].command(request),'nnjava')
        controls.extend(dict(pass_id=len(controls)//4,request=request,position=pre+i,wall_ns=x[i+1],gpu_ns=x[i+129]) for i in [0,63,64,127])
    write_csv('nnjava-trace-controls.csv',controls)
mark('complete')
