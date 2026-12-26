"""Reproduce the numerical gates, paired measurements and GPU profile tables from this evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
e=here/"evidence"
for line in (e/"SHA256SUMS").read_text().splitlines():
    digest,name=line.split("  ",1)
    if hashlib.sha256((e/name).read_bytes()).hexdigest()!=digest: raise ValueError(name)
b=e/"baseline"; c=e/"prefill-candidate"
ids=here/"reference/frozen/tokens.csv"
def repeat(script,*args):
    subprocess.run([sys.executable,"-B",here/script,*args],check=True,stdout=subprocess.DEVNULL)
def same(ref,dest):
    for f in dest.iterdir():
        if (ref/f.name).read_bytes()!=f.read_bytes(): raise ValueError(f"Archived analysis differs: {f.name}")
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    for tag,ref,alt,prev in (("stock",b/"llama",b/"nnjava",b/"parity"),
                            ("candidate-ref",b/"llama",c/"nnjava",c/"parity-llama"),("candidate-stock",b/"nnjava",c/"nnjava",c/"parity-nnjava")):
        repeat("score.py",ref,alt,"--tokens",ids,"--out",tmp/tag)
        same(prev,tmp/tag)
    repeat("times.py",b/"timings.csv",b/"tokens-timed.csv","--gate",tmp/"stock/gate.json","--out",tmp/"perf")
    same(b/"performance",tmp/"perf")
    repeat("profile.py",b/"nnjava",tmp/"profile")
    same(b/"performance",tmp/"profile")
    repeat("candidate_results.py",c,tmp/"candidate")
    same(c,tmp/"candidate")
    d=e/"optimized-duel"
    repeat("times.py",d/"timings.csv",d/"tokens-timed.csv","--gate",tmp/"candidate-ref/gate.json","--out",tmp/"duel")
    same(d/"performance",tmp/"duel")
print("Verified evidence hashes, three full-vocabulary logit comparisons, paired timings and profiling tables.")
