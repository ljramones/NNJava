"""Alternate the qualified explicit prompt mode and llama.cpp on one physical device."""
import argparse
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
p=argparse.ArgumentParser(description=__doc__)
for key in ("code","gpu","model","tokens","stock","candidate","ref","out"):
    p.add_argument("--"+key,type=Path,required=True)
a=p.parse_args()
src=a.code.resolve()/"step10"
sys.path.insert(0,str(src))
from java_build import build
from run import Engine,digest,utc,MODEL_SHA,TOKEN_SHA
lock=int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
os.fstat(lock)
if digest(a.model)!=MODEL_SHA or digest(a.tokens)!=TOKEN_SHA:
    raise ValueError("Inputs changed")
for partner in ("llama","nnjava"):
    gate=json.loads((a.candidate/("parity-"+partner)/"gate.json").read_text())
    if gate["verdict"]!="PASS" or gate["passing_positions"]!=9: raise ValueError("Candidate parity unavailable")
with (a.candidate/"candidate-summary.csv").open() as f:
    pp=next(r for r in csv.DictReader(f) if r["phase"]=="prefill512")
    if int(pp["direct_wins"])!=4 or float(pp["aggregate_speedup"])<1.1:
        raise ValueError("Candidate has not earned a new paired comparison")
out=a.out.resolve()
out.mkdir(parents=True,exist_ok=False)
nn=out/"nnjava";ll=out/"llama"
nn.mkdir();ll.mkdir()
cp=build(a.gpu.resolve(),out/"classes")
java=["java","--enable-native-access=ALL-UNNAMED","-Xmx9g","-Dnnjava.step10.allowFp16Reconstruction=true",
      "-cp",cp,"org.dynamisengine.nn.step10.Main","serve",str(a.model.resolve()),str(a.tokens.resolve()),str(nn)]
native=[a.ref.resolve(),"bench",a.model.resolve(),a.tokens.resolve(),ll]
def mark(s):
    lv=subprocess.check_output([a.stock/"thermal"],text=True).strip()
    print(utc(),s,"thermal="+lv,flush=True)
    with (out/"events.txt").open("a") as f: print(utc(),s,"thermal="+lv,file=f)
mark("load both resident engines")
with ExitStack() as stack:
    je=Engine(stack,java,out/"nnjava.log",lock)
    if je.command("direct")!=["result","direct","224"]: raise ValueError("Candidate coverage differs")
    le=Engine(stack,native,out/"llama.log",lock)
    engines={"nnjava":je,"llama.cpp":le}
    mark("warm each")
    for eng in engines.values(): eng.command("warm")
    with (out/"timings.csv").open("w",newline="") as f,(out/"tokens-timed.csv").open("w",newline="") as g:
        w=csv.writer(f);v=csv.writer(g)
        w.writerow(("round","order","engine","pp512_ns","tg128_ns"));v.writerow(("round","order","engine","step","position","ns"))
        for r,order in enumerate((("nnjava","llama.cpp"),("llama.cpp","nnjava"),("llama.cpp","nnjava"),("nnjava","llama.cpp"))):
            for j,name in enumerate(order):
                mark(f"round {r} order {j} {name}")
                values=list(map(int,engines[name].command("bench")[2:]))
                if len(values)!=130 or min(values)<=0: raise ValueError("Missing measurements")
                w.writerow((r,j,name,*values[:2]));f.flush()
                for i,ns in enumerate(values[2:]): v.writerow((r,j,name,i,4096+i,ns))
                g.flush()
subprocess.run([sys.executable,"-B",src/"times.py",out/"timings.csv",out/"tokens-timed.csv","--gate",a.candidate/"parity-llama/gate.json","--out",out/"performance"],check=True)
mark("comparison complete")
