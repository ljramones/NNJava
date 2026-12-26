"""Verify the sealed reference, capture independent NNJava logits, then time 512-token prompt calls."""
import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import subprocess

from reference import DOCS, HERE, STEP10, assert_lock, digest, pin, seal, write_json
from score_prefill import accuracy, orders, timing
from java_build import build
from run import Engine, utc

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("model","reference","gpu","out"):p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args(); fd=assert_lock(); pinned=pin(a.model)
    selected=json.loads((a.reference/"selection.json").read_text())
    if selected["checkpoint"]!=pinned["checkpoint_sha256"] or seal(a.reference)!=selected["documents"]:
        raise ValueError("Reference seal failed before loading NNJava")
    a.out.mkdir(parents=True,exist_ok=False)
    cp=build(a.gpu.resolve(),a.out/"classes")
    java=["java","--enable-native-access=ALL-UNNAMED","-Xmx9g","-Dnnjava.step10.allowFp16Reconstruction=true","-cp",cp,
        "org.dynamisengine.nn.step10.IndependentPrefill",str(a.model.resolve()),str(a.reference.resolve()),str(a.out.resolve())]
    meta=dict(nnjava=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip(),
        dynamisgpu=subprocess.check_output(["git","rev-parse","HEAD"],cwd=a.gpu,text=True).strip(),
        reference_seal_sha256=digest(a.reference/"selection.json"),checkpoint_sha256=pinned["checkpoint_sha256"],
        start=utc(),nnjava_tracked_dirty=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=HERE,text=True),
        power=subprocess.check_output(["pmset","-g","custom"],text=True),jvm=java)
    write_json(a.out/"run.json",meta)
    def mark(event):
        print(utc(),event,flush=True)
        with (a.out/"events.txt").open("a") as f:print(utc(),event,file=f)
    with ExitStack() as stack:
        mark("load NNJava")
        engine=Engine(stack,java,a.out/"engine.log",fd)
        for doc in DOCS:
            for arm in ("packed","direct") if doc!="legal" else ("direct","packed"):
                mark("capture "+doc+" "+arm);engine.command("capture "+doc+" "+arm)
        mark("score all native, packed and direct full-vocabulary comparisons")
        verdict=accuracy(a.reference,a.out,a.out/"scores")
        if verdict["verdict"]!="PASS":raise ValueError("Numerical gate failed; all scores preserved")
        with (a.out/"timings.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n");w.writerow(["document","pair","order","arm","wall_ns"])
            for doc in DOCS:
                mark("warm both routes "+doc)
                for arm in ("packed","direct"):engine.command("bench "+doc+" "+arm)
                for i,pair in enumerate(orders(doc),1):
                    for j,arm in enumerate(pair,1):
                        mark(f"pair {doc} {i} {arm}")
                        elapsed=int(engine.command("bench "+doc+" "+arm)[-1])
                        if elapsed<=0:raise ValueError("Clock read failed")
                        w.writerow([doc,i,j,arm,elapsed]);f.flush()
    timing(a.out,a.out/"scores")
    mark("complete")
if __name__=="__main__":main()
