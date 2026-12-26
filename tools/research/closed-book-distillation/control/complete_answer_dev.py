"""One development-only diagnostic after the two-position gate failed. No main-fit phase."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
C=ROOT/"control"
R=ROOT/"runs"
def read(p):
    return json.loads(p.read_text())
def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines()]
def save(p,x):
    p.write_text(json.dumps(x,indent=2)+"\n")
def now():
    return datetime.now(timezone.utc).isoformat()
def main():
    fd=int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    assert not read(C/"development-gate.json")["pass"]
    f=C/"full-answer-development-protocol.json"
    conf=read(f)
    assert hashlib.sha256((C/"chosen-development.jsonl").read_bytes()).hexdigest()==conf["input_sha256"]
    chosen=rows(C/"chosen-development.jsonl")[0]["id"]
    orig=next(r for r in rows(R/"dev-source/answers.jsonl") if r["id"]==chosen)
    assert orig["stop"]=="eog" and orig["positions"]==conf["quota"]
    save(C/"full-answer-lock.json",dict(utc=now(),pid=os.getpid(),fd=fd))
    train=R/"diagnostic-full-dev-train"
    cold=R/"diagnostic-full-dev-reload"
    def call(args):
        subprocess.run([sys.executable,"-B",str(C/"limit.py"),"420",sys.executable,"-B",str(ROOT/"model/phase.py"),"--input",str(C/"chosen-development.jsonl"),"--cap","24","--lr","0.02",*args],check=True,pass_fds=(fd,))
    call(["--out",str(train),"--mode","train","--arm","ordinary","--epochs","24","--short-quota",str(conf["quota"]),"--long-quota",str(conf["quota"]),"--probe-after"])
    call(["--out",str(cold),"--mode","student","--load",str(train/"adapter.bin")])
    save(C/"full-answer-release.json",dict(utc=now()))
if __name__=="__main__":
    main()
