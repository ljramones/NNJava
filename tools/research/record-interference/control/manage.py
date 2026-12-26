"""Run the frozen native phases and release conditional inference only after scoring."""
import hashlib
import json
import subprocess
import sys,time
from jobs import ROOT,CONTROL,read,save,submit,wait,now

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def until(path):
    while not path.exists():time.sleep(.5)
def run(name):
    save(CONTROL/"progress.json",dict(stage=name,utc=now()))
    submit(name);wait(name)
def mode_phases(pairs,mode):
    for pair in pairs:run(pair+"-"+mode)
    frozen={}
    for pair in pairs:
        fit=ROOT/"runs"/(pair+"-"+mode)
        frozen[pair]={str(p.relative_to(fit)):sha(p) for p in sorted(fit.rglob("*.bin")) if p.is_file()}
        if not frozen[pair]:raise RuntimeError(f"Missing saved {pair} {mode} models")
    save(CONTROL/(mode+"-checkpoints.json"),dict(utc=now(),sha256=frozen))
    for pair in pairs:run(pair+"-"+mode+"-cold")
def score(mode,bell=False):
    until(CONTROL/"score-ready")
    args=[sys.executable,"-B",str(ROOT/"data/score.py"),mode]
    if bell:args.append("--bell-only")
    subprocess.run(args,cwd=ROOT,check=True)
    return read(ROOT/"data/results"/mode/"decision.json")
def main():
    until(CONTROL/"replay-ready")
    run("replay")
    until(CONTROL/"group-ready")
    until(CONTROL/"fixture-ready")
    pairs=["bell","p1","p2","p3","p4"]
    mode_phases(pairs,"fixed")
    result=score("fixed")
    fresh=result["trigger_live_fresh"]
    bell=result["trigger_live_bell_only"]
    save(CONTROL/"live-release.json",dict(utc=now(),run_live=fresh or bell,all_fresh=fresh,bell_only=bool(bell and not fresh),scored_sha256=sha(ROOT/"data/results/fixed/decision.json")))
    if fresh or bell:
        mode_phases(pairs if fresh else ["bell"],"live")
        score("live",bell=not fresh)
    save(CONTROL/"hardware-complete.json",dict(utc=now(),fixed_pairs=pairs,live_pairs=pairs if fresh else ["bell"] if bell else []))
    (CONTROL/"finish").touch()
    print("All required hardware phases complete.",flush=True)
if __name__=="__main__":
    try:main()
    except Exception as exc:
        save(CONTROL/"progress.json",dict(stage="recoverable failure",error=repr(exc),utc=now()))
        raise
