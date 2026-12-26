"""One acquired lock, one foreground M4 model stage at a time."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "control"
def utc():
    return datetime.now(timezone.utc).isoformat()
def main():
    fd = int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    filename = Path(tempfile.gettempdir()) / f"dynamisgpu-step5-{os.getuid()}.lock"
    assert os.path.samestat(os.fstat(fd), filename.stat())
    seq = 1
    while True:
        ticket = CONTROL / f"stage-{seq:02d}.json"
        if not ticket.is_file():
            if (CONTROL / "finished-queue").is_file():
                break
            time.sleep(0.5)
            continue
        spec = json.loads(ticket.read_text())
        start = utc()
        clock = time.monotonic()
        print(start, spec['label'], flush=True)
        with (CONTROL / f"stage-{seq:02d}.log").open("x") as log:
            run = subprocess.run(spec["argv"], cwd=ROOT, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT)
        result = dict(**spec, started=start, ended=utc(), seconds=time.monotonic()-clock, exit=run.returncode, sequence=seq)
        with (CONTROL / "stages.jsonl").open("a") as sink:
            print(json.dumps(result), file=sink, flush=True)
        print(result["ended"], spec["label"], result["exit"], flush=True)
        seq += 1
if __name__ == "__main__":
    main()
