"""Wait for an atomic model phase completion marker, then score it without GPU access."""
from pathlib import Path
import os, sys,time
base=Path(__file__).resolve().parent
phase=sys.argv[1]
assert phase in ('train','promotion','fresh','sealed','wording')
marker=base.parent/'model'/'results'/(phase+'-complete.json')
while not marker.is_file():time.sleep(1.)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
os.execv(sys.executable,[sys.executable,'-B',str(base/'run.py'),phase])
