import subprocess,sys,time
from pathlib import Path
here=Path(__file__).resolve().parent
for split,phases in [('dev',['dev','keydev','devswitch','devrandom']),('fresh',['fresh','keyfresh'])]:
    while not all((here.parent/'model/results'/stage/'complete.json').exists() for stage in phases):time.sleep(1)
    subprocess.run([sys.executable,'-B',str(here/'analysis.py'),split],check=True)
