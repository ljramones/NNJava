"""Run individual Step 27 model phases serially with the shared hardware lock held."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "control"
QUEUE = CONTROL / "queue"
PHASES = {"bridge-student", "bridge-source", "dev-parent", "dev-source", "dev-train", "dev-reload", "dev-verify", "train-ordinary", "train-first", "train-adaptive", "cold-a", "cold-b", "cold-c", "cold-d"}
def timestamp():
    return datetime.now(timezone.utc).isoformat()
def write(path, obj):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)
def main():
    lock_fd = int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
    write(CONTROL / "lock.json", {"pid": os.getpid(), "utc": timestamp()})
    while not (CONTROL / "finish").exists():
        requests = sorted(QUEUE.glob("*.request.json"))
        if not requests:
            time.sleep(0.4)
            continue
        pending = requests[0]
        name = pending.name.split(".")[0]
        working = QUEUE / (name + ".running.json")
        pending.rename(working)
        start = timestamp()
        phase = json.loads(working.read_text())["phase"]
        result = {"phase": phase, "start": start}
        try:
            if phase not in PHASES:
                raise ValueError(phase)
            cmd = ["/usr/bin/python3", "-B", str(CONTROL / "phase.py"), phase]
            with (QUEUE / (name + ".log")).open("w") as log:
                done = subprocess.run(cmd, cwd=ROOT, env=environment, pass_fds=(lock_fd,), stdout=log, stderr=subprocess.STDOUT)
            result.update(argv=cmd, exit=done.returncode)
        except Exception as error:
            result.update(exit=125, error=repr(error))
        result["end"] = timestamp()
        write(QUEUE / (name + ".done.json"), result)
        print(name, result["exit"], flush=True)
    write(CONTROL / "released.json", {"utc": timestamp()})
if __name__ == "__main__":
    main()
