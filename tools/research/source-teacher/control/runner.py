"""Run only the pinned offline Step 26 pilot phases under the shared M4 lock."""
from datetime import datetime,timezone
from pathlib import Path
import os,json,subprocess,time
root=Path('/private/tmp/nnjava-step26')
control=root/'control';queue=control/'queue'
def stamp():return datetime.now(timezone.utc).isoformat()
def put(file,value):
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(file)
assert os.environ.get('DYNAMISGPU_BENCHMARK_LOCK_FD')
put(control/'lock.json',dict(pid=os.getpid(),utc=stamp()))
print('Step 26 M4 lock acquired',flush=True)
env=dict(os.environ,HF_HOME='/private/tmp/step23-arch/hf-cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTORCH_ENABLE_MPS_FALLBACK='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
allowed={'smoke','dev','devswitch','devrandom','fresh','keydev','keyfresh'}
while not (control/'finish').exists():
    pending=sorted(queue.glob('*.request.json'))
    if not pending:
        time.sleep(.5);continue
    req=pending[0];name=req.name.removesuffix('.request.json');spec=req.with_name(name+'.running.json');req.rename(spec)
    start=stamp();phase=json.loads(spec.read_text())['phase'];err=None
    if phase in allowed:argv=['/usr/bin/python3','-B',str(root/'model/phase.py'),phase]
    elif phase=='repair-calibration':argv=['/private/tmp/step23-arch/env4/bin/python','-B',str(root/'repair/measure.py')]
    else:argv=[]
    try:
        if not argv:rc=126
        else:
            with (queue/(name+'.log')).open('a') as log:
                rc=subprocess.run(argv,cwd=str(root),stdout=log,stderr=subprocess.STDOUT,env=env,pass_fds=(int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']),)).returncode
    except Exception as e:
        rc=125;err=repr(e)
    put(queue/(name+'.done.json'),dict(phase=phase,start=start,end=stamp(),exit=rc,argv=argv,error=err))
    print(name,rc,flush=True)
put(control/'released.json',dict(utc=stamp()))
