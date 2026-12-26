"""Run the Step 25 offline model phases in order under the existing benchmark lock."""
import json, os, pathlib, subprocess, time
from datetime import datetime, timezone
P=pathlib.Path('/private/tmp/nnjava-step25-v2')
C=P/'control'; Q=C/'queue'
OLD=pathlib.Path('/private/tmp/step23-arch')
PYTHON=str(OLD/'env4/bin/python')
def now(): return datetime.now(timezone.utc).isoformat()
def put(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)
assert 'DYNAMISGPU_BENCHMARK_LOCK_FD' in os.environ
env=os.environ.copy()
env.update({'HF_HOME':str(OLD/'hf-cache'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TOKENIZERS_PARALLELISM':'false','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','PYTORCH_ENABLE_MPS_FALLBACK':'0','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
put(C/'native-lock.json',dict(start=now(),pid=os.getpid()))
print('Step 25 holds the native benchmark lock',flush=True)
while not (C/'native-finish').exists():
    jobs=sorted(Q.glob('*.request.json'))
    if not jobs:
        time.sleep(0.5)
        continue
    request=jobs[0]; name=request.name.removesuffix('.request.json')
    spec=request.with_name(name+'.running.json'); request.rename(spec)
    start=now(); argv=json.loads(spec.read_text())['argv']
    allowed=argv[:2]==[PYTHON,'-B'] and (
        argv[2:5]==[str(OLD/'evaluate.py'),'loop','graded'] and len(argv)==6 and argv[5] in [str(P/'model'/('anchor'+str(n))) for n in range(2,8)] or
        len(argv)==4 and argv[2]==str(P/'model/measure.py') and argv[3] in ('setup','train','promotion','fresh','sealed','wording'))
    if not allowed: code=126
    else:
        cwd=OLD if argv[2]==str(OLD/'evaluate.py') else P/'model'
        with (Q/(name+'.log')).open('a') as log:
            code=subprocess.run(argv,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']),)).returncode
    put(Q/(name+'.done.json'),dict(start=start,end=now(),exit=code,argv=argv))
    print(name,code,flush=True)
put(C/'native-released.json',dict(end=now()))
