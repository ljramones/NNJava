"""Submit fixed Step 25 model phases to the single local benchmark controller."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
phase=sys.argv[1]
queue=root.parent/'control/queue'
py='/private/tmp/step23-arch/env4/bin/python'
if phase.startswith('anchor'):
    out=root/phase
    out.mkdir(exist_ok=False)
    cmd=[py,'-B','/private/tmp/step23-arch/evaluate.py','loop','graded',str(out)]
    cwd='/private/tmp/step23-arch'
else:
    cmd=[py,'-B',str(root/'measure.py'),phase];cwd=str(root)
env=dict(HF_HOME='/private/tmp/step23-arch/hf-cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONNOUSERSITE='1',PYTORCH_ENABLE_MPS_FALLBACK='0')
job=sys.argv[2] if len(sys.argv)>2 else phase
obj={'argv':cmd,'cwd':cwd,'env':env}
p=queue/(job+'.pending')
p.write_text(json.dumps(obj,indent=2))
p.rename(queue/(job+'.request.json'))
