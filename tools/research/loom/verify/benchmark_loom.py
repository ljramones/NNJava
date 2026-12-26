"""Matched full-vocabulary MPS trajectories; fresh resident process per measured arm."""
from pathlib import Path
import csv, hashlib, json, os, resource, subprocess, sys, time
R=Path(os.environ['LOOM_ROOT']); DEV=Path(__file__).resolve().parent
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def model_setup(name):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_grad_enabled(False)
    path=Path(os.environ['LOOM_MODEL']) if name=='loom' else Path(os.environ.get('PYTHIA_MODEL',str(Path(os.environ['LOOM_MODEL']).parent/name)))
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=name=='loom',dtype=torch.bfloat16).eval().to('mps')
    if name=='loom':
        module=sys.modules[type(model).__module__]
        original=module.strict_causal_attention
        def attention(q,k,v,mask):
            assert q.shape[-1]==100 and v.shape[-1]==80
            return original(q,k,torch.nn.functional.pad(v,(0,20)),mask)[...,:80]
        module.strict_causal_attention=attention
    return model
def ids():
    return list(map(int,(R/'results/oracle/latest/ids.txt').read_text().split()))
def oracle(out):
    import torch,numpy as np
    seq=ids()[:5];m=model_setup('loom')
    t=torch.tensor([seq],device='mps')
    y=m(input_ids=t).logits[0].float().cpu().numpy()
    ctl=np.fromfile(R/'results/oracle/latest/short.f32',dtype='<f4').reshape(y.shape)
    np.asarray(y,dtype='<f4').tofile(out/'original-mps.f32')
    d=y-ctl;maxabs=np.abs(d).max(axis=1); rel=np.linalg.norm(d,axis=1)/np.linalg.norm(ctl,axis=1)
    c=json.loads((R/'results/oracle/latest/calibration.json').read_text())['chunk']
    result={'mps_cpu':{'max_abs':maxabs.tolist(),'rel_l2':rel.tolist()},
            'cpu_gate':{'max_abs':max(.10,2*c['max_abs']),'rel_l2':max(.005,2*c['rel_l2'])},
            'mps_gate':{'max_abs':max(.35,2*c['max_abs'],2*float(maxabs.max())),
                        'rel_l2':max(.015,2*c['rel_l2'],2*float(rel.max()))}}
    write(out/'gates.json',result);print(result,flush=True)
    # Keep same-backend full/chunk controls to localize any later long-context discrepancies.
    full=ids();allids=torch.tensor([full],device='mps')
    with torch.inference_mode():
        x=m.model(input_ids=allids,use_cache=True)
        output=m.compute_logits(x.last_hidden_state[:,[0,31,127,1023,2046,2047],:])[0].float().cpu().numpy()
        np.asarray(output,dtype='<f4').tofile(out/'long.f32')
        del x
        parts=[];cache=None
        for start,end,rows in [(0,128,[0,31,127]),(128,1024,[895]),(1024,2047,[1022]),(2047,2048,[0])]:
            x=m.model(input_ids=allids[:,start:end],use_cache=True,past_key_values=cache);cache=x.past_key_values
            parts.append(m.compute_logits(x.last_hidden_state[:,rows,:])[0].float().cpu().numpy())
        np.asarray(np.concatenate(parts),dtype='<f4').tofile(out/'long_chunk.f32')
def cache_storage(cache):
    def measure(tensors):
        stores={}
        logical=0
        for t in tensors:
            st=t.untyped_storage()
            stores[st._cdata]=st.nbytes()
            logical+=t.numel()*t.element_size()
        return {'logical':logical,'backing_bytes':sum(stores.values()),'unique_storages':len(stores)}
    previous=getattr(cache,'loom_m',[])
    kv=[t for layer in cache.layers for t in (layer.keys,layer.values) if t is not None]
    return {'previous_matrices':measure(previous),'kv':measure(kv),'all':measure([*previous,*kv])}
def timed_python(name,out):
    import torch
    seq=ids();model=model_setup(name)
    base=model.model if name=='loom' else model.gpt_neox
    w=model.get_output_embeddings().weight
    def step(ts,cache):
        # Both models expose a BF16 hidden state and a 50,304-way FP32 head/readback.
        y=base(input_ids=torch.tensor([ts],device='mps'),use_cache=True,past_key_values=cache)
        logits=torch.nn.functional.linear(y.last_hidden_state[:,-1].float(),w.float()).cpu().numpy()
        return y.past_key_values,logits
    step(seq[:3],None)
    records=[]
    for start,extra in [(128,16),(2040,8)]:
        cache=None
        for offset in range(extra+1):
            t=time.perf_counter_ns();cache,values=step(seq[:start] if offset==0 else [seq[start+offset-1]],cache)
            dt=(time.perf_counter_ns()-t)/1e6
            records.append({'depth':start,'offset':offset,'ms':dt,'mps_allocated':torch.mps.current_allocated_memory(),
                            'driver_allocated':torch.mps.driver_allocated_memory(),'sha256':hashlib.sha256(values.tobytes()).hexdigest()})
            if offset in (0,1,extra):
                records[-1]['cache_storage']=cache_storage(cache)
        del cache
    write(out,dict(records=records,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
def timing(out):
    order=['pythia','loom','java','java','loom','pythia']
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    for i,key in enumerate(order):
        if key=='java':
            cmd=json.loads((R/'build/java.json').read_text())+['org.dynamisengine.nn.research.loom.Profile',str(out/f'{i}-{key}.csv'),
                str(R/'results/oracle/latest/ids.txt'),os.environ['LOOM_MODEL']]
        else:cmd=[sys.executable,'-B',str(Path(__file__)),key,str(out/f'{i}-{key}.json')]
        with (out/f'{i}-{key}.log').open('w') as log:
            status=subprocess.run(['/usr/bin/time','-l',*cmd],pass_fds=(fd,),stdout=log,stderr=subprocess.STDOUT)
        if status.returncode:raise RuntimeError((key,status.returncode,(out/f'{i}-{key}.log').read_text()[-700:]))
        print('Measured',key,i,flush=True)
if __name__=='__main__':
    stage=sys.argv[1];out=Path(sys.argv[2])
    if stage=='calibrate-mps':oracle(out)
    elif stage=='timing':timing(out)
    else:timed_python(stage,out)
