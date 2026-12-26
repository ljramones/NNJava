"""Serialize Step 29 native work on the system-wide M4 benchmark lock."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "control"
QUEUE = CONTROL / "queue"
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(p.read_text())
def save(p,obj):
    tmp=p.with_suffix(".pending")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(p)
def names():
    return {"replay"} | {p+"-"+m+s for p in ("bell","p1","p2","p3","p4") for m in ("fixed","live") for s in ("","-cold")}
def command(name):
    if name not in names():raise ValueError(name)
    if name=="replay":return [sys.executable,"-B",str(ROOT/"replay/run.py")]
    pair,mode,*cold=name.split("-")
    if mode=="live" and not read(CONTROL/"live-release.json")["run_live"]:raise RuntimeError("Live confirmation requires positive attribution signal")
    phase=[sys.executable,"-B",str(ROOT/"group/phase.py")]
    data=ROOT/"data"/pair
    fit=ROOT/"runs"/(pair+"-"+mode)
    if cold:return phase+["eval","--input",str(data/"eval.jsonl"),"--fits",str(fit),"--out",str(ROOT/"runs"/name)]
    return phase+["train","--input",str(data/"teach.jsonl"),"--out",str(fit),"--mode",mode]
def done(name):
    matches=sorted(QUEUE.glob("*_"+name+".done.json"))
    return read(matches[-1]) if matches else None
def submit(name):
    command(name)
    already=list(QUEUE.glob("*_"+name+".*.json"))
    if already:
        last=done(name)
        if last and last["exit"]!=0:raise RuntimeError("Prior failure: "+str(last))
        return
    save(QUEUE/(str(time.time_ns())+"_"+name+".request.json"),dict(name=name))
def wait(name):
    while (result:=done(name)) is None:time.sleep(.6)
    if result["exit"]!=0:raise RuntimeError(str(result))
    return result
def worker():
    fd=int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","HF_HUB_OFFLINE":"1","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
    save(CONTROL/"lock.json",dict(utc=now(),pid=os.getpid(),device="Larry's M4 Max",fd=fd))
    while not (CONTROL/"finish").exists():
        pending=sorted(QUEUE.glob("*.request.json"))
        if not pending:
            time.sleep(.4);continue
        current=pending[0];stem=current.name.split(".")[0];watch=QUEUE/(stem+".running.json");current.rename(watch)
        name=read(watch)["name"];t=time.monotonic();record=dict(name=name,start=now())
        try:
            argv=command(name)
            with (QUEUE/(stem+".log")).open("w") as log:
                p=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,pass_fds=(fd,),env=env,start_new_session=True)
                try:rc=p.wait(timeout=5400)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=8)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
                    rc=124
            record.update(exit=rc,argv=argv)
        except Exception as exc:record.update(exit=125,error=repr(exc))
        record.update(end=now(),seconds=time.monotonic()-t)
        save(QUEUE/(stem+".done.json"),record)
        print(name,record["exit"],flush=True)
    save(CONTROL/"released.json",dict(utc=now()))
if __name__=="__main__":
    if len(sys.argv)==1:worker()
    else:
        for n in sys.argv[1:]:submit(n)
