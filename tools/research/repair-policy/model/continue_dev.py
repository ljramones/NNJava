"""Run development in stage order. Sealed jobs require separate frozen decisions."""
import json, subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
q=root.parent/'control/queue'
for name, following in zip(('anchor2','setup','train'),('setup','train',None)):
    done=q/(name+'.done.json')
    while not done.is_file():
        time.sleep(1)
    state=json.loads(done.read_text())
    print(name,state['exit'],flush=True)
    if state['exit']!=0:
        raise SystemExit(state['exit'])
    if following is not None and not any(q.glob(following+'.*.json')):
        subprocess.run([sys.executable,'-B',str(root/'submit_phase.py'),following],check=True)
