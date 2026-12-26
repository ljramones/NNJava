"""Regenerate the score and timing tables in an extracted study tree, and compare to the originals."""
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
def fingerprint():
    paths=list((ROOT/'score/out').glob('*'))
    paths+=list((ROOT/'audit').glob('*.csv'))+list((ROOT/'audit').glob('*.json'))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
def main():
    prior=fingerprint()
    for script in ['score/parse.py','runner/check.py','score/evaluate.py','audit/timing.py','audit/score_check.py']:
        subprocess.run([sys.executable,'-B',script],cwd=ROOT,check=True)
    after=fingerprint()
    if prior and prior!=after:
        changed={k for k in prior.keys()|after.keys() if prior.get(k)!=after.get(k)}
        raise RuntimeError(f'Recomputed tables differ: {changed}')
    print(f'{len(after)} derived files verified.')
if __name__=='__main__':
    main()
