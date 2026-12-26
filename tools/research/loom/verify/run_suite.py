"""Rerun the standalone reference qualification under the same machine-wide benchmark lock."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

STAGES=('oracle','calibrate-mps','java-cpu','java-mps','score','timing')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path,help='Root containing build/java.json')
    p.add_argument('--loom',required=True,type=Path);p.add_argument('--pythia',required=True,type=Path)
    p.add_argument('--book',required=True,type=Path);p.add_argument('--python',default=sys.executable)
    p.add_argument('--stages',nargs='+',choices=STAGES,default=STAGES)
    args=p.parse_args()
    root=args.out.resolve();source=Path(__file__).resolve().parent
    java=json.loads((root/'build/java.json').read_text())
    model=args.loom.resolve()
    for f in (model/'config.json',args.pythia/'config.json',args.book):
        if not f.is_file():raise FileNotFoundError(f)
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    inherited=os.environ.get('DYNAMISGPU_BENCHMARK_LOCK_FD')
    with (os.fdopen(os.dup(int(inherited)),'r+') if inherited else lock.open('a+')) as gate:
        if inherited:
            if not os.path.samestat(os.fstat(gate.fileno()),lock.stat()):raise RuntimeError('unexpected inherited benchmark lock')
        else:
            fcntl.flock(gate,fcntl.LOCK_EX)
        env=dict(os.environ,LOOM_ROOT=str(root),LOOM_MODEL=str(model),PYTHIA_MODEL=str(args.pythia.resolve()),LOOM_BOOK=str(args.book.resolve()),
                 DYNAMISGPU_BENCHMARK_LOCK_FD=str(gate.fileno()),PYTORCH_ENABLE_MPS_FALLBACK='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 HF_HOME=str(root/'hf-cache'),PYTHONDONTWRITEBYTECODE='1')
        for stage in args.stages:
            d=root/'results'/stage;d.mkdir(parents=True,exist_ok=True)
            attempt=d/f'attempt-{max([0]+[int(p.name.split("-")[-1]) for p in d.glob("attempt-*")])+1}'
            attempt.mkdir()
            if stage.startswith('java-'):
                cmd=[*java,'org.dynamisengine.nn.research.loom.Verify',stage[5:],str(attempt),str(root/'results/oracle/latest'),str(model)]
            elif stage in ('oracle','score'):
                cmd=[args.python,'-B',str(source/f'{stage}.py'),str(attempt)]
            else:
                cmd=[args.python,'-B',str(source/'benchmark_loom.py'),stage,str(attempt)]
            print(stage, attempt,flush=True)
            with (attempt/'stage.log').open('w') as log:
                status=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,pass_fds=(gate.fileno(),),env=env)
            if status.returncode:
                print((attempt/'stage.log').read_text()[-2500:],file=sys.stderr);raise SystemExit(status.returncode)
            marker=d/'successful-attempt';marker.symlink_to(attempt);marker.replace(d/'latest')
if __name__=='__main__': main()
