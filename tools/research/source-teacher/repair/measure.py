"""Apply Step 25's fixed weights, tokenizer, answer decoder and precision maps to the new development fixture."""
import sys,json,hashlib,time
from pathlib import Path
r=Path(__file__).resolve().parent
old=Path('/private/tmp/nnjava-step25-v2')
sys.path.insert(0,str(old/'model'))
# Load the prior model harness explicitly to avoid importing this same-named program.
import importlib.util
s=importlib.util.spec_from_file_location('step25_measure',old/'model/measure-v1.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
start=time.time(); data=r/'calibration.jsonl'; plan=json.loads((r/'protocol.json').read_text())
assert m.digest(data)==plan['fixture_sha256']
assert m.digest(old/'model/loop-recurrent-q4.safetensors')==json.loads((old/'model/quant-recipe.json').read_text())['archive']
assert m.torch.backends.mps.is_available()
m.torch.manual_seed(2301);m.torch.set_num_threads(1)
with m.torch.inference_mode():
    model,tok=m.load();params=m.load_file(str(m.ASSETS/'model.safetensors'));packed=m.load_file(str(old/'model/loop-recurrent-q4.safetensors'))
    rows=m.lines(data)
    for mode,depths in [('bf16',(4,)),('q4',(2,4,8))]:
        m.set_weights(model,params,packed,mode)
        for depth in depths:
            act=f'{mode}_d{depth}';m.evaluate(model,tok,rows,depth,act,r/'results/calibration'/(act+'.jsonl'))
(r/'hardware.json').write_text(json.dumps(dict(start_unix=start,end_unix=time.time(),device='mps',model_sha256=m.digest(m.ASSETS/'model.safetensors'),harness_sha256=m.digest(m.__file__)),indent=2)+'\n')
