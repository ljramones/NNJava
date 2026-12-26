"""Core-pass and cache conformance on neutral teacher-forced prefixes, under the inherited hardware lock."""
import sys
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.dont_write_bytecode = True
import gc
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import traceback
import torch
import transformers
from adapter import available_arms, load

here = Path(__file__).resolve().parent
runs = here.parent / "runs"
runs.mkdir(exist_ok=True)
protocol = json.loads((here/"qualification-protocol.json").read_text())
text = ("A river flows beside a small orchard. A notebook describes the trees, the bridge and the path on the other bank. " * 8)
suffix = " The sky stayed blue through the quiet morning."
def save(path, obj):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)

def trace_call(model, arm, ids, cache=None):
    ledger=[]
    hooks=[]
    for i,layer in enumerate(model.net.model.layers):
        def observe(module, args, kwargs, physical=i):
            ledger.append(dict(physical=physical,core_step=kwargs.get("step"),kv_index=module.self_attn.layer_idx))
        hooks.append(layer.register_forward_pre_hook(observe,with_kwargs=True))
    try:
        out,cache = model.prefill(ids) if cache is None else model.decode(ids[0], cache)
    finally:
        for hook in hooks:
            hook.remove()
    physical = list(range(28)) if arm == "qwen" else list(range(7))+list(range(7,21))*3+list(range(21,28))
    steps = [None]*28 if arm == "qwen" else [None]*7+[i for i in range(3) for _ in range(14)]+[None]*7
    assert physical==[x["physical"] for x in ledger] and steps==[x["core_step"] for x in ledger]
    assert list(range(len(physical)))==[x["kv_index"] for x in ledger]
    assert len(cache.layers)==len(physical)
    device = model.device.type
    assert all(l.keys.device.type==device and l.values.device.type==device for l in cache.layers)
    assert out.device.type==device
    return ledger,cache

def metrics(a,b,kind,n,offset,criteria):
    a=a.float().cpu(); b=b.float().cpu()
    assert a.shape==b.shape==(151936,) and torch.isfinite(a).all() and torch.isfinite(b).all()
    d=b-a
    av,ai=a.topk(2)
    bv,bi=b.topk(2)
    margin=float(av[0]-av[1])
    mx=float(d.abs().max())
    rel=float(d.norm()/a.norm())
    clear=margin>=criteria["clear_winner_minimum_margin"]
    equal=int(ai[0])==int(bi[0])
    return dict(kind=kind,prefix=n,offset=offset,values=a.numel(),relative_l2=rel,
                max_abs=mx,rmse=float(d.square().mean().sqrt()),cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)),
                reference_top2=ai.tolist(),compared_top2=bi.tolist(),reference_top_logits=av.tolist(),compared_top_logits=bv.tolist(),
                clear=clear,top_equal=equal,passed=rel<=criteria["maximum_relative_l2"] and mx<=criteria["maximum_absolute_error"] and (equal or not clear))

def check(arm,device,dtype,result):
    cpu=load(arm,"cpu",dtype)
    target=load(arm,device,dtype) if device!="cpu" else cpu
    allids=cpu.tokenizer.encode(text,add_special_tokens=False)
    nextids=cpu.tokenizer.encode(suffix,add_special_tokens=False)
    example=target.render("Write one sentence about a quiet river.")
    assert example==cpu.render("Write one sentence about a quiet river.")
    rendered=target.detokenize(example)
    assert "<|im_start|>assistant" in rendered and "<think>\n\n</think>" not in rendered
    result.update(dict(model_class=type(target.net).__name__,load_differences=target.load_info,attention_implementation=target.net.config._attn_implementation,
                       input_device=device,parameter_devices=sorted({v.device.type for v in target.net.parameters()}),
                       parameter_dtypes=sorted({str(v.dtype) for v in target.net.parameters()}),
                       template_example=rendered,template_token_ids=example,template_sha256=hashlib.sha256(target.tokenizer.chat_template.encode()).hexdigest(),
                       stop_ids=sorted(target.stop_ids),vocabulary=target.net.config.vocab_size,comparisons=[]))
    assert result['parameter_devices']==[device] and result['parameter_dtypes']==["torch."+dtype]
    assert result["attention_implementation"]=="eager"
    t,cache=trace_call(target,arm,allids[:9])
    td,_=trace_call(target,arm,[nextids[0]],cache)
    result["prefill_layer_calls"]=t
    result["decode_layer_calls"]=td
    criteria=protocol["numeric_limits"][dtype]
    for n in protocol["prefix_lengths"]:
        ids=allids[:n]
        a,ac=cpu.prefill(ids)
        b,bc=target.prefill(ids)
        for offset in range(max(protocol["compared_teacher_forced_continuation_offsets"])+1):
            if offset:
                a,ac=cpu.decode(nextids[offset-1],ac)
                b,bc=target.decode(nextids[offset-1],bc)
            if offset not in protocol["compared_teacher_forced_continuation_offsets"]:
                continue
            af=cpu.prefill(ids+nextids[:offset])[0] if offset else a
            bf=target.prefill(ids+nextids[:offset])[0] if offset else b
            comparisons=[("CPU full vs device full",af,bf),("CPU cached vs device cached",a,b)]
            if offset:
                comparisons.extend([("CPU full vs CPU cached",af,a),("device full vs device cached",bf,b)])
            for kind,x,y in comparisons:
                result['comparisons'].append(metrics(x,y,kind,n,offset,criteria))
    return all(r['passed'] for r in result['comparisons'])

def main():
    if "DYNAMISGPU_BENCHMARK_LOCK_FD" not in os.environ:
        raise RuntimeError("Run under the Step 37 common benchmark lock.")
    torch.set_num_threads(6)
    receipt=dict(qualified=False,arms=available_arms(),utc=datetime.now(timezone.utc).isoformat(),torch=torch.__version__,
                 transformers=transformers.__version__,mps_cpu_op_fallback=os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],attempts=[])
    for device,dtype in protocol["device_candidates_in_order"]:
        tests={}
        attempt=dict(device=device,dtype=dtype,arms=tests)
        receipt["attempts"].append(attempt)
        if device=="mps" and not torch.backends.mps.is_available():
            attempt["error"]="MPS not available"
            continue
        for arm in available_arms():
            result={}
            tests[arm]=result
            try:
                result["passed"]=check(arm,device,dtype,result)
            except Exception:
                result["error"]=traceback.format_exc()
                result["passed"]=False
            print(arm,device,dtype,result["passed"],result.get("error",""),flush=True)
            save(runs/"qualification-progress.json",receipt)
            gc.collect()
            if device=="mps":
                torch.mps.empty_cache()
        if all(x["passed"] for x in tests.values()):
            receipt.update(qualified=True,device=device,dtype=dtype,accelerated=(device=="mps"))
            break
    save(runs/"qualification.json",receipt)
    if not receipt["qualified"]:
        raise SystemExit("No common qualified route; inspect qualification.json.")
if __name__=="__main__":
    main()
