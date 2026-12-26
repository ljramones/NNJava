"""Diagnose the two frozen failures by changing only the native prefix output-selection policy."""
import argparse
import json
import subprocess
from pathlib import Path
from reference import DOCS, HERE, assert_lock, digest, load_rows, pin, seal, write_json
from score import logits,metrics
from score_prefill import save_csv

def score_controls(reference, nn, out):
    raw=json.loads((reference/"selection.json").read_text())
    if seal(reference)!=raw["documents"]:raise ValueError("Reference changed")
    rows=[]
    for doc in DOCS:
        for pos in [p for p in raw["documents"][doc]["selected"] if p<512]:
            name=f"logits-{pos}.f32"
            sources={"all":reference/doc/name,"sparse":out/doc/"sparse"/name,"single":out/doc/"single"/name,
                    "packed":nn/doc/"packed"/name,"direct":nn/doc/"direct"/name}
            vals={k:logits(v) for k,v in sources.items()}
            for src,dst in (("all","sparse"),("all","single"),("single","sparse"),
                            ("sparse","packed"),("sparse","direct"),("single","packed"),("single","direct")):
                rows.append(dict(document=doc,position=pos,reference=src,candidate=dst,reference_sha256=vals[src][1],
                    candidate_sha256=vals[dst][1],**metrics(vals[src][0],vals[dst][0])))
    save_csv(out/"comparisons.csv",rows)
    summary={}
    for r in rows:
        key=r["reference"]+"-"+r["candidate"]
        group=summary.setdefault(key,dict(rows=0,passes=0,top1_agrees=0,max_kl=0.0,max_abs=0.0,failures=[]))
        group["rows"]+=1;group["passes"]+=r["verdict"]=="PASS";group["top1_agrees"]+=r.get("top1_agrees",0)
        group["max_kl"]=max(group["max_kl"],r["kl_ref_candidate_nats"]);group["max_abs"]=max(group["max_abs"],r["max_abs_logits"])
        if r["verdict"]!="PASS":group["failures"].append([r["document"],r["position"],r["failed_checks"]])
    write_json(out/"summary.json",summary)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("bin","model","reference","nn","out"):p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args();fd=assert_lock();pin(a.model)
    original=json.loads((a.nn/"scores/accuracy.json").read_text())
    if original["verdict"]!="FAIL" or original["reference_selection_sha256"]!=digest(a.reference/"selection.json"):
        raise ValueError("Expected sealed original failure")
    if seal(a.reference)!=json.loads((a.reference/"selection.json").read_text())["documents"]:raise ValueError("Reference changed")
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"native.log").open("wb") as log:
        subprocess.run([a.bin,a.model,HERE/"prompts",a.out,a.reference],check=True,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
    if "offloaded 33/33 layers to GPU" not in (a.out/"native.log").read_text():raise ValueError("GPU offload")
    write_json(a.out/"receipt.json",dict(binary_sha256=digest(a.bin),checkpoint=digest(a.model),frozen_selection=digest(a.reference/"selection.json"),
               revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))
    print(json.dumps(score_controls(a.reference,a.nn,a.out)),flush=True)
if __name__=="__main__":main()
