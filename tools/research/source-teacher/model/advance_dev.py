"""Release each development stage once its independently frozen operating point exists."""
import json,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent.parent
for prev,gate,phase in [('dev','frozen-tau.json','devswitch'),('devswitch','frozen-rate.json','devrandom')]:
    while not ((root/'model/results'/prev/'complete.json').exists() and (root/'score'/gate).is_file()):
        failed=[p for p in (root/'control/queue').glob(f'*-{prev}.done.json') if json.loads(p.read_text()).get('exit',0)!=0]
        if failed:raise RuntimeError(f'Native stage failed: {failed}')
        time.sleep(.5)
    subprocess.run([sys.executable,'-B',str(root/'model/submit.py'),phase],check=True)
