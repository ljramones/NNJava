"""Materialize precommitted development calibration immediately after each stage commits."""
from pathlib import Path
import json,time
from calibrate import freeze,RESULTS
for stage,operating_point in [('dev','tau'),('devswitch','rate')]:
    while not (RESULTS/stage/'complete.json').is_file():time.sleep(.5)
    record=freeze(operating_point)
    print(operating_point,json.dumps(record),flush=True)
