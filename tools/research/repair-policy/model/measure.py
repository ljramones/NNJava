"""Offline MPS Step 25 measurement. One complete prompt per forward, frozen BF16 representations."""
import csv
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parent
OLD=Path('/private/tmp/step23-arch')
LEG=OLD/'results/graded/loop/attempt-1'
ASSETS=OLD/'assets/loop'
OUT=ROOT/'results'
DATA=ROOT.parent/'data'
sys.path.insert(0,str(DATA))
GROUPS=[f'b{i}{kind}' for i in range(3) for kind in ('attn','mlp')]
BASE='q4_d4'
COLORS=['red','blue','green','black']
PHASES={'setup','train','promotion','fresh','sealed','wording'}

def digest(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
        return h.hexdigest()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');t.replace(p)
def read(p):return json.loads(Path(p).read_text())
def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
def tensor_hash(t):return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def group_of(key):
    for i in range(3):
        for kind in ('attn','mlp'):
            if key.startswith(f'gpt.transformer.h.blocks.{i}.{kind}.') and key.endswith('.weight'):
                return f'b{i}{kind}'
def load(dtype=torch.bfloat16):
    kwargs=dict(trust_remote_code=True,local_files_only=True)
    tokenizer=AutoTokenizer.from_pretrained(str(ASSETS),**kwargs)
    model,loading=AutoModelForCausalLM.from_pretrained(str(ASSETS),dtype=dtype,use_safetensors=True,output_loading_info=True,**kwargs)
    assert not {k:v for k,v in loading.items() if k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs') and v},loading
    return model.eval().to('mps'), tokenizer

def make_quant(original):
    packed={};report={}
    for name,t in original.items():
        grp=group_of(name)
        if not grp: continue
        assert t.dtype==torch.bfloat16 and t.ndim==2 and t.shape[1]%64==0
        x=t.float().reshape(t.shape[0],-1,64)
        scale=x.abs().amax(dim=-1)/7
        q=torch.round(x/torch.where(scale>0,scale,1).unsqueeze(-1)).clamp(-7,7).to(torch.int16)+8
        nib=(q[...,0::2] | (q[...,1::2]<<4)).to(torch.uint8).contiguous()
        packed[name+'.codes']=nib
        packed[name+'.scales']=scale.contiguous()
        report[name]={'group':grp,'shape':list(t.shape),'source_sha256':tensor_hash(t),'bytes_bf16':t.numel()*2,'bytes_codes':nib.numel(),'bytes_scales':scale.numel()*4,
                      'codes_sha256':tensor_hash(nib),'scale_sha256':tensor_hash(scale)}
    assert len(report)==12 and all(sum(v['bytes_bf16'] for v in report.values() if v['group']==g)<=48*1024**2 for g in GROUPS)
    pack=ROOT/'loop-recurrent-q4.safetensors'
    tmp=pack.with_suffix('.tmp');save_file(packed,str(tmp));tmp.replace(pack)
    check=load_file(str(pack))
    assert all(torch.equal(v,check[k]) for k,v in packed.items())
    write(ROOT/'quant-recipe.json',{'input':digest(ASSETS/'model.safetensors'),'archive':digest(pack),'tensor_count':len(original),
          'total_source_bytes':sum(t.numel()*2 for t in original.values()),'tensors':report,'quantized_archive_bytes':pack.stat().st_size,
          'base_config':'q4_d4','execution_dtype':'torch.bfloat16','algorithm':'see measurement-plan.json'})
def set_weights(model,original,packed,mode):
    for name,t in model.named_parameters():
        group=group_of(name)
        if group is None:continue
        if mode=='bf16' or group==mode:
            value=original[name]
        else:
            codes=packed[name+'.codes']
            q=torch.stack((codes&15,codes>>4),dim=-1).reshape(*codes.shape[:-1],64).to(torch.float32)-8
            value=(q*packed[name+'.scales'].unsqueeze(-1)).reshape(t.shape).to(torch.bfloat16)
        t.copy_(value.to(t.device))
    torch.mps.synchronize()
def ledger_path(split,action):return OUT/split/(action+'.jsonl')
def token_record(tok,r):
    ids=tok.encode(r['prompt'],add_special_tokens=False)
    choices=r['choices']
    candidates=[]
    for c in choices:
        full=tok.encode(r['prompt']+' '+c,add_special_tokens=False)
        assert full[:-1]==ids,(r['id'],c)
        candidates.append(full[-1])
    assert len(set(candidates))==len(choices)
    return ids,candidates
def evaluate(model,tok,rows,depth,action,dest,legacy=False):
    if dest.exists():
        old=lines(dest)
        assert len(old)==len(rows) and [r['id'] for r in old]==[r['id'] for r in rows]
        return old
    from rubric import score_generated as score
    steps=[1/depth]*depth
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+f'.partial-{time.time_ns()}')
    records=[]
    with tmp.open('x') as fd:
        for r in rows:
            ids,candidates=token_record(tok,r)
            seq=ids[:];generated=[];reason='max_tokens'
            start=time.perf_counter()
            modelwork=0
            for i in range(8):
                modelwork+=len(seq)*depth
                x=torch.tensor([seq],dtype=torch.long,device='mps')
                y=model(input_ids=x,steps=steps).logits[0,-1].to(torch.float32)
                if i==0:
                    y_cpu=y.cpu()
                    assert torch.isfinite(y_cpu).all().item()
                    scores=y_cpu[candidates].tolist()
                    choice_idx=max(range(len(scores)),key=scores.__getitem__)
                    top=int(y_cpu.argmax().item())
                else:
                    top=int(y.argmax().item())
                if top==tok.eos_token_id:
                    generated.append(top);reason='eos';break
                generated.append(top);seq.append(top)
                txt=tok.decode(generated,skip_special_tokens=True)
                if any(part.strip() for part in txt.split('\n')[:-1]):
                    reason='newline';break
            elapsed=time.perf_counter()-start
            txt=tok.decode(generated,skip_special_tokens=True)
            opts=r['choices'];gi=opts.index(r['answer'])
            margin=scores[gi]-max(s for j,s in enumerate(scores) if j!=gi)
            row={'id':r['id'],'action':action,'passes':depth,'gold':r['answer'],'generated':txt,'generated_ids':generated,
                'stop':reason,'new_tokens':len(generated),'prompt_tokens':len(ids),'seconds':elapsed,'work_token_passes':modelwork,
                'correct':bool(score(txt,r['answer'])),'choice':opts[choice_idx],'choice_correct':choice_idx==gi,
                'candidate_scores':scores,'candidate_ids':candidates,'margin':margin,'ties':scores.count(scores[choice_idx])}
            records.append(row);fd.write(json.dumps(row,allow_nan=False)+'\n')
    tmp.replace(dest)
    print(dest,len(records),f'{sum(r["seconds"] for r in records):.2f}s',flush=True)
    return records
def features(model,tok):
    root=ROOT.parent/'policy/embedding-input.json'
    bank=read(root)
    result={};cost={}
    final=model.gpt.transformer.norm_f
    store=[]
    def after_norm(module,args,out):store.append(out[0,-1,:].detach())
    hook=final.register_forward_hook(after_norm)
    try:
        for w in bank:
            ids=tok.encode(w['text'],add_special_tokens=False)
            st=time.perf_counter();model(input_ids=torch.tensor([ids],device='mps'),steps=[0.25]*4)
            h=store.pop().float().cpu()
            assert h.shape==(2048,) and torch.isfinite(h).all()
            result[w['id']]=h.reshape(64,32).mean(-1).tolist()
            cost[w['id']]={'seconds':time.perf_counter()-st,'token_ids':ids,'token_passes':4*len(ids),'full_hidden_sha256':tensor_hash(h)}
    finally:hook.remove()
    write(OUT/'features.json',result);write(OUT/'features-cost.json',{'model_revision':'2b4fbaaf4e2510353ef7cfe07a07c671b5226739','input_sha256':digest(root),'features':cost})
def tie_check(tok):
    rows={r['id']:r for r in lines('/private/tmp/step23/graded/probe.jsonl')}
    checks=[]
    model,tok=load(torch.float32)
    for d in (2,4,8):
        for old in lines(LEG/f'loop{d}.jsonl'):
            if old['task']!='two_hop' or old['ties']<2:continue
            row=rows[old['id']]
            ids=tok.encode(row['prompt'],add_special_tokens=False)
            y=model(input_ids=torch.tensor([ids],device='mps'),steps=[1/d]*d).logits[0,-1].float().cpu()
            scores={k:y[i].item() for k,i in old['candidate_ids'].items()}
            checks.append({'id':old['id'],'depth':d,'bf16':old['candidate_logits'],'fp32_execution':scores,'bf16_choice':old['choice'],'fp32_choice':max(scores,key=scores.get),'gold':old['gold']})
    write(OUT/'fp32-ties.json',checks)
    del model
def size_bytes(p):return sum(x.numel()*x.element_size() for x in p)
def groupscores(rows,result):
    grouped=defaultdict(list)
    for a,b in zip(rows,result):
        grouped[(a['problem'],a['pair_id'])].append(bool(b['correct']))
    assert all(len(v)==2 for v in grouped.values())
    return {key:all(v) for key,v in grouped.items()}
def run_train(model,tok,orig,packed,rows):
    for mode in ('bf16','q4'):
        set_weights(model,orig,packed,mode)
        for d in (2,4,8):evaluate(model,tok,rows,d,f'{mode}_d{d}',ledger_path('train',f'{mode}_d{d}'))
    base=groupscores(rows,lines(ledger_path('train','q4_d4')))
    probs=sorted({r['problem'] for r in rows})
    folds={p:i%2 for i,p in enumerate(probs)}
    candidates=[]
    for group in GROUPS:
        set_weights(model,orig,packed,group)
        res=evaluate(model,tok,rows,4,group+'_d4',ledger_path('train-screen',group+'_d4'))
        vals=groupscores(rows,res)
        gains=[sum(int(vals[k])-int(base[k]) for k in vals if folds[k[0]]==i) for i in (0,1)]
        candidates.append({'group':group,'fold_net_gains':gains,'gained':[list(k) for k in vals if vals[k] and not base[k]],
            'lost':[list(k) for k in vals if base[k] and not vals[k]],'eligible':min(gains)>0})
    eligible=[x for x in candidates if x['eligible']]
    selected=max(eligible,key=lambda x:sum(x['fold_net_gains']))['group'] if eligible else None
    actions=[f'{m}_d{d}' for m in (['q4','r4'] if selected else ['q4']) for d in (2,4,8)]
    write(ROOT/'selection.json',{'untouched':BASE,'restore_group':selected,'actions':actions,'folds':folds,'training_sha256':digest(DATA/'train.jsonl'),'candidates':candidates})
    if selected:
        set_weights(model,orig,packed,selected)
        for d in (2,4,8):
            evaluate(model,tok,rows,d,f'r4_d{d}',ledger_path('train',f'r4_d{d}'))
def main(phase):
    assert phase in PHASES and torch.backends.mps.is_available()
    torch.manual_seed(2301);torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    meta=read(OLD/'meta/loop-verified.json')
    assert meta['revision']=='2b4fbaaf4e2510353ef7cfe07a07c671b5226739'
    for n,ref in meta['files'].items():assert digest(ASSETS/n)==ref['sha256']
    orig=load_file(str(ASSETS/'model.safetensors'));assert all(x.dtype==torch.bfloat16 for x in orig.values())
    st=time.perf_counter(); model,tok=load()
    if phase=='setup':
        anchor=ROOT/'anchor2'
        checks={}
        for n in ('tokens.jsonl','loop2.jsonl','loop4.jsonl','loop8.jsonl'):
            checks[n]={'current':digest(anchor/n),'archived':digest(LEG/n)}
        write(OUT/'anchor-match.json',checks)
        assert all(v['current']==v['archived'] for v in checks.values()),checks
        features(model,tok)
        make_quant(orig)
        packed=load_file(str(ROOT/'loop-recurrent-q4.safetensors'))
        rr=[{'id':r['id'],'pair_id':r['pair'],'prompt':r['prompt'],'answer':r['gold'],'choices':COLORS} for r in lines('/private/tmp/step23/graded/probe.jsonl') if r['task']=='two_hop']
        for m in ('bf16','q4'):
            set_weights(model,orig,packed,m)
            for d in (2,4,8):evaluate(model,tok,rr,d,f'{m}_d{d}',ledger_path('legacy',f'{m}_d{d}'),legacy=True)
        del model;torch.mps.empty_cache()
        tie_check(tok)
    else:
        input_file='wording-open.jsonl' if phase=='wording' else phase+'.jsonl'
        rows=lines(DATA/input_file)
        if phase=='wording':
            assert {r['split'] for r in rows}=={'train','promotion','fresh'}
        assert len({r['id'] for r in rows})==len(rows)
        packed=load_file(str(ROOT/'loop-recurrent-q4.safetensors'))
        toks=[]
        for r in rows:
            ids,choices=token_record(tok,r);toks.append({'id':r['id'],'ids':ids,'choices':choices})
        write(OUT/(phase+'-inputs.json'),toks)
        if phase=='train':
            run_train(model,tok,orig,packed,rows)
        else:
            sel=read(ROOT/'selection.json')
            for m in ['bf16','q4']+(['r4'] if sel['restore_group'] else []):
                set_weights(model,orig,packed,sel['restore_group'] if m=='r4' else m)
                for d in ((4,) if m=='bf16' else (2,4,8)):
                    evaluate(model,tok,rows,d,f'{m}_d{d}',ledger_path(phase,f'{m}_d{d}'))
    write(OUT/(phase+'-complete.json'),{'elapsed_seconds':time.perf_counter()-st,'phase':phase,'device':'mps',
        'fallback':os.getenv('PYTORCH_ENABLE_MPS_FALLBACK'),'dtype':'BF16','versions':{p:importlib.metadata.version(p) for p in ['torch','transformers','tokenizers','safetensors']},
        'measurer_sha256':digest(__file__),'source_model_sha256':digest(ASSETS/'model.safetensors'),'plan_sha256':digest(ROOT/'measurement-plan.json')})
if __name__=='__main__':
    with torch.inference_mode():main(sys.argv[1])
