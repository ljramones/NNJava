"""Submit validated NNJava phases to one serial controller holding the shared benchmark lock."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,re,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
C=ROOT/"control";Q=C/"queue";RUNS=ROOT/"runs"
def now():return datetime.now(timezone.utc).isoformat()
def save(p,data):
    temp=p.with_suffix(".writing")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    temp.replace(p)
def read(p):return json.loads(p.read_text())
def checked(base,part):
    resolved=(base/part).resolve()
    if not resolved.is_relative_to(base) or not resolved.is_file():raise ValueError(f"Missing/outside study: {part}")
    return resolved
def validate(job):
    name=job["name"]
    if not re.fullmatch(r"[a-z][a-z0-9-]{2,59}",name):raise ValueError(name)
    mode=job["mode"];arm=job.get("arm","parent")
    if mode not in {"train","student","source"} or arm not in {"parent","later","diag-early","diag-full"}:raise ValueError((mode,arm))
    path=checked(ROOT, job["input"])
    if not any(path.is_relative_to(ROOT/d) for d in ("data","control","policy")):raise ValueError(path)
    if "fresh" in str(path.relative_to(ROOT)) and not (C/"contest-release.json").exists():raise RuntimeError("Fresh evaluation is sealed")
    if name.startswith("search-") and not (C/"qualification-passed.json").exists():raise RuntimeError("Qualification required before development search")
    if mode=="train" and any(part in path.name.lower() for part in ["test","holdout","unrelated"]):raise ValueError("Held-out inputs are outside training scope")
    args=["--input",str(path),"--out",str(RUNS/name),"--mode",mode]
    if mode=="train":args+=["--arm",arm]
    for key,default,bounds in [("epochs",1,(1,250)),("cap",32,(1,64)),("short_quota",8,(1,64)),("long_quota",16,(1,64))]:
        val=job.get(key,default)
        if type(val) is not int or not bounds[0]<=val<=bounds[1]:raise ValueError((key,val))
        args+=["--"+key.replace("_","-"),str(val)]
    args+=["--lr","0.02"]
    if job.get("load"):
        if mode!="student" and not (name.startswith("fresh-") and mode=="train" and arm in {"parent","later"} and (C/"contest-release.json").exists()):
            raise ValueError("The only training resume is an authorized live second-stage fresh fit")
        args+=["--load",str(checked(RUNS,job["load"]))]
    return args
def submit(name,input,mode,**options):
    job=dict(name=name,input=input,mode=mode,**options)
    if any(Q.glob("*_"+name+".done.json")):
        d=next(Q.glob("*_"+name+".done.json"))
        if read(d)["exit"]==0:return
        raise ValueError(f"Prior attempt failed: {d.name}")
    if any(Q.glob("*_"+name+".*.json")):return
    validate(job)
    save(Q/(str(time.time_ns())+"_"+name+".request.json"),job)
def runner():
    fd=int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    save(C/"lock.json",dict(utc=now(),pid=os.getpid(),native_fd=fd))
    while not (C/"finish").exists():
        pending=sorted(Q.glob("*.request.json"))
        if not pending:
            time.sleep(.35);continue
        p=pending[0];stem=p.name.split(".")[0];watched=Q/(stem+".running.json");p.rename(watched)
        job=read(watched)
        t=time.monotonic();result=dict(name=job["name"],start=now())
        try:
            args=validate(job)
            limit=job.get("seconds_ceiling",3600)
            if type(limit) is not int or not 1 <= limit <= 3600:raise ValueError("Invalid process ceiling")
            cmd=["/usr/bin/python3","-B",str(C/"limit.py"),str(limit),"/usr/bin/python3","-B",str(ROOT/"model/phase.py"),*args]
            with (Q/(stem+".log")).open("w") as f:
                rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,pass_fds=(fd,),env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","HF_HUB_OFFLINE":"1","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}).returncode
            result.update(exit=rc)
        except Exception as exc:
            result.update(exit=125,error=repr(exc))
        result.update(end=now(),seconds=time.monotonic()-t)
        save(Q/(stem+".done.json"),result)
        print(stem,result["exit"],flush=True)
    save(C/"released.json",dict(utc=now()))
def wait(name):
    while not (done:=list(Q.glob("*_"+name+".done.json"))):
        time.sleep(.6)
    assert len(done)==1 and read(done[0])["exit"]==0,done
    return read(done[0])
if __name__=="__main__":runner()
