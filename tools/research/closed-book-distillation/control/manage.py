"""Release each hardware stage only after its prerequisites and integrity checks pass."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
C=ROOT/"control"
Q=C/"queue"
def read(p):
    return json.loads(p.read_text())
def run(file,*args):
    subprocess.run([sys.executable,"-B",str(ROOT/file),*args],cwd=ROOT,check=True)
def current(phase):
    matches=sorted(Q.glob("*-"+phase+".done.json"))
    return read(matches[-1]) if matches else None
def wait(phase):
    while current(phase) is None:
        time.sleep(2)
    record=current(phase)
    if record["exit"]:
        raise RuntimeError(f"{phase} exited {record['exit']}")
def queue(phase):
    if not any(Q.glob("*-"+phase+".*.json")):
        run("control/submit.py",phase)
    wait(phase)
def note(stage):
    p=C/"progress.json"
    p.write_text(json.dumps(dict(stage=stage,utc=datetime.now(timezone.utc).isoformat()),indent=2)+"\n")
    print(stage,flush=True)
def main():
    wait("dev-train");wait("dev-reload")
    run("audit/gates.py","development")
    if not read(C/"development-gate.json")["pass"]:
        note("Development exit criterion reached. Reserved training and evaluation remain closed.")
        (C/"finish").touch()
        return
    freeze=read(C/"freeze.json")
    for name in ("model/Step27.java","model/Adapter.java","control/method.json","control/teaching-order.jsonl","data/eval.jsonl","score/protocol.md"):
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==freeze["sha256"][name],name
    for phase in freeze["arm_order"]:
        note(phase)
        queue(phase)
    run("audit/gates.py","training")
    for phase in ("cold-a","cold-b","cold-c","cold-d"):
        note(phase)
        queue(phase)
    (C/"finish").touch()
    run("control/blind_outputs.py")
    note("Hardware complete. Locked predictions ready for blind scoring.")
if __name__=="__main__":
    try: main()
    except Exception as e:
        note(f"Recoverable controller exception: {e!r}")
        raise
