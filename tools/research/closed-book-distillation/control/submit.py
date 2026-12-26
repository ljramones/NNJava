from pathlib import Path
import json
import sys
import time
from runner import PHASES, QUEUE
for phase in sys.argv[1:]:
    if phase not in PHASES:
        raise ValueError(phase)
    target = QUEUE / (str(time.time_ns()) + "-" + phase + ".request.json")
    tmp = target.with_suffix(".pending")
    tmp.write_text(json.dumps({"phase": phase}) + "\n")
    tmp.rename(target)
    print(target.name)
