"""Compare the explicit FP16-reconstructed prompt route against the ordinary checkpoint route."""
import argparse
from contextlib import ExitStack
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser(description=__doc__)
for arg in ("code","gpu","model","tokens","stock","out"):
    p.add_argument("--"+arg,type=Path,required=True)
a=p.parse_args()
src=a.code.resolve()/"step10"
sys.path.insert(0,str(src))
from java_build import build
from run import Engine, digest, MODEL_SHA, TOKEN_SHA, utc
lock=int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
os.fstat(lock)
stock=a.stock.resolve()
out=a.out.resolve()
if not (stock/"parity/gate.json").exists() or json.loads((stock/"parity/gate.json").read_text())["verdict"]!="PASS":
    raise ValueError("Missing passing baseline logit gate")
if not (stock/"nnjava/profile-stages.csv").exists():
    raise ValueError("Missing baseline model trace")
if digest(a.model)!=MODEL_SHA or digest(a.tokens)!=TOKEN_SHA:
    raise ValueError("Input hashes differ")
out.mkdir(parents=True,exist_ok=True)
attempt=out/("candidate-"+str(len(list(out.glob("candidate-*")))+1))
attempt.mkdir()
nn=attempt/"nnjava"
nn.mkdir()
cp=build(a.gpu.resolve(),attempt/"classes")
java=["java","--enable-native-access=ALL-UNNAMED","-Xmx9g","-Dnnjava.step10.allowFp16Reconstruction=true",
      "-cp",cp,"org.dynamisengine.nn.step10.Main","serve",str(a.model.resolve()),str(a.tokens.resolve()),str(nn)]
def stage(text):
    level=subprocess.check_output([stock/"thermal"],text=True).strip()
    print(utc(),text,"thermal="+level,flush=True)
    with (attempt/"events.txt").open("a") as f: print(utc(),text,"thermal="+level,file=f)
def activate(engine,arm):
    answer=engine.command(arm)
    if arm=="direct" and int(answer[2])!=224:
        raise ValueError("Incomplete numerical range qualification "+str(answer))

(attempt/"source-revision.txt").write_text(subprocess.check_output(["git","rev-parse","HEAD"],cwd=src,text=True))
stage("load candidate")
with ExitStack() as stack:
    e=Engine(stack,java,attempt/"candidate.log",lock)
    activate(e,"direct")
    stage("candidate logit capture")
    e.command("capture")
    for arm in ("llama","nnjava"):
        subprocess.run([sys.executable,"-B",src/"score.py",stock/arm,nn,"--tokens",a.tokens,"--out",attempt/("parity-"+arm)],check=True)
    stage("warm each route")
    for arm in ("direct","exact"):
        activate(e,arm);e.command("warm")
    with (attempt/"trials.csv").open("w",newline="") as f,(attempt/"steps.csv").open("w",newline="") as g:
        w=csv.writer(f);v=csv.writer(g)
        w.writerow(("round","order","arm","pp512_ns","tg128_ns"))
        v.writerow(("round","order","arm","position","wall_ns"))
        for r,order in enumerate((("exact","direct"),("direct","exact"),("direct","exact"),("exact","direct"))):
            for j,arm in enumerate(order):
                stage(f"round {r} order {j} {arm}")
                activate(e,arm)
                values=list(map(int,e.command("bench")[2:]))
                if len(values)!=130 or min(values)<=0: raise ValueError("Invalid trial")
                w.writerow((r,j,arm,*values[:2]));f.flush()
                for i,ns in enumerate(values[2:]): v.writerow((r,j,arm,4096+i,ns))
                g.flush()
stage("candidate complete")
