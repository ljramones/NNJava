"""Original CPU forward controls, with explicit reference-only numerical calibration."""
import hashlib, json, os, resource, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
asset=Path(os.environ['LOOM_MODEL'])
torch.set_num_threads(8)
torch.set_grad_enabled(False)
tokenizer=AutoTokenizer.from_pretrained(asset,local_files_only=True)
book=Path(os.environ['LOOM_BOOK']).read_text()
ids=tokenizer.encode(book[24000:55000],add_special_tokens=False)[:2048]
assert len(ids)==2048
(out/'ids.txt').write_text('\n'.join(map(str,ids))+'\n')
model=AutoModelForCausalLM.from_pretrained(asset,trust_remote_code=True,local_files_only=True,dtype=torch.bfloat16).eval()
ledger={}
def save(name, values):
    values=values.detach().cpu().float().numpy().astype('<f4')
    path=out/(name+'.f32')
    values.tofile(path)
    ledger[name]=dict(shape=list(values.shape),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def calibrate(a,b):
    a=a.float();b=b.float()
    return dict(max_abs=(a-b).abs().max().item(),rel_l2=(a-b).norm().item()/a.norm().item(),rms=(a-b).square().mean().sqrt().item())
def hidden(tokens,state=None):
    return model.model(input_ids=torch.tensor([tokens]),past_key_values=state,use_cache=True)
def logits(h, pos):
    return model.compute_logits(h.last_hidden_state[:,pos,:])[0]

with torch.inference_mode():
    # Log only the short call: these hooks return the original tensors untouched.
    att=model.model.layers[0].loom_mha
    orig_shift=att._m_shift_and_norm; orig_read=att._m_read
    def shift(*args):
        z=orig_shift(*args);save('shift',z.squeeze(0));return z
    def read(m,arm,*args):
        z=orig_read(m,arm,*args);save('read_'+arm,z.squeeze(0));return z
    def record_layer(mod,args,z):
        save('layer_x',z[0].squeeze(0));save('layer_m',z[1].squeeze(0))
    att._m_shift_and_norm=shift; att._m_read=read
    hook=model.model.layers[0].register_forward_hook(record_layer)
    short=hidden(ids[:5]); q=logits(short,list(range(5)));save('short',q)
    hook.remove();att._m_shift_and_norm=orig_shift;att._m_read=orig_read
    repeat=logits(hidden(ids[:5]),list(range(5)))
    p=hidden(ids[:3]);suffix=hidden(ids[3:5],p.past_key_values)
    calibration=dict(repeat=calibrate(q,repeat),chunk=calibrate(q[3:],logits(suffix,[0,1])))
    assert calibration['repeat']['max_abs']==0
    (out/'calibration.json').write_text(json.dumps(calibration,indent=2)+'\n')
    alt=ids[:4]+[ids[5]]; assert ids[4]!=ids[5];save('fork',logits(hidden(alt),[4]))
    save('parent_after_fork',logits(hidden(ids[:6]),[5]))
    save('position0',logits(hidden(ids[:1]),[0]))
    del p,suffix,short
    start=time.monotonic();h=hidden(ids)
    positions=[0,31,127,1023,2046,2047]; save('long',logits(h,positions))
    print('2048 original CPU logits ready',time.monotonic()-start,flush=True)
    del h
    # Separate diagnostics on identical chunk boundaries. These never widen the frozen gates.
    state=None; parts=[]
    for startrow,stop,selected in [(0,128,[0,31,127]),(128,1024,[895]),(1024,2047,[1022]),(2047,2048,[0])]:
        current=hidden(ids[startrow:stop],state)
        state=current.past_key_values
        parts.append(logits(current,selected))
    save('long_chunk',torch.cat(parts,dim=0))
    report=dict(reference='unaltered author CPU BF16 forward operators',threads=torch.get_num_threads(),
                tokens=2048,positions=positions,calibration=calibration,outputs=ledger,
                peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/'reference.json').write_text(json.dumps(report,indent=2)+'\n')
