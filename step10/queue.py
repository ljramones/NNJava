"""Wait for the DynamisGPU controller's benchmark lock before starting the Step 10 driver."""
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
gpu=Path(sys.argv[1]).resolve()
command=[sys.executable,str(gpu/"scripts/with-benchmark-lock.py"),"--",sys.executable,"-B",str(here/"run.py"),"--gpu",str(gpu),*sys.argv[2:]]
end=time.monotonic()+3600
while True:
    status=subprocess.call(command)
    if status!=75 or time.monotonic()>=end:
        raise SystemExit(status)
    time.sleep(15)
