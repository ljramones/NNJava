"""Recompute every retained three-way full-vocabulary comparison and the paired prefill rates."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

from reference import ANCHORS, DOCS, STEP10, digest, load_rows, seal, write_json
from score import GATE_DIGEST, logits, metrics

PAIRS = (("packed","direct"),("direct","packed"),("direct","packed"),("packed","direct"))

def orders(doc):
    return tuple(tuple(reversed(pair)) if doc=="legal" else pair for pair in PAIRS)

def save_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fields,lineterminator="\n");w.writeheader();w.writerows(rows)

def accuracy(ref, run, out):
    out.mkdir(parents=True,exist_ok=True)
    if digest(STEP10/"logits-gate.md")!=GATE_DIGEST: raise ValueError("Step 10 gate changed")
    selected=json.loads((ref/"selection.json").read_text())
    if seal(ref)!=selected["documents"]: raise ValueError("Reference file changed after the selection seal")
    rows=[]; shifts=[]
    for doc in DOCS:
        selected_doc=selected["documents"][doc]
        positions=selected_doc["selected"]
        roots={"llama":ref/doc,"packed":run/doc/"packed","direct":run/doc/"direct"}
        for arm,folder in roots.items():
            if digest(folder/"tokens.csv")!=selected_doc["input_sha256"]: raise ValueError(f"{doc}/{arm}: input mismatch")
            if {p.name for p in folder.glob("*.f32")}!={f"logits-{p}.f32" for p in positions}:
                raise ValueError(f"{doc}/{arm}: full-vector coverage mismatch")
        tokens=load_rows(roots["llama"]/"tokens.csv")
        for p in positions:
            values={arm:logits(folder/f"logits-{p}.f32") for arm,folder in roots.items()}
            common=dict(document=doc,position=p,input_token=int(tokens[p]["input_token"]),phase="prefix" if p<512 else "decode",
                        anchor=int(p in ANCHORS),native_near=int(p in selected_doc["near_prefix"]+selected_doc["near_decode"]))
            stats={}
            for a,b in (("llama","packed"),("llama","direct"),("packed","direct")):
                s=metrics(values[a][0],values[b][0]);stats[a,b]=s
                rows.append(dict(**common,reference=a,candidate=b,reference_sha256=values[a][1],candidate_sha256=values[b][1],**s))
            if all("ref_top1" in s for s in stats.values()):
                n=stats["llama","packed"]["ref_top1"];a=stats["llama","packed"]["candidate_top1"];b=stats["llama","direct"]["candidate_top1"]
                category=("all_agree" if a==n else "same_disagreement") if b==a else (
                    "introduced" if a==n else "corrected" if b==n else "different_disagreement")
                shifts.append(dict(**common,native_top1=n,packed_top1=a,direct_top1=b,
                    native_margin=stats["llama","direct"]["ref_top1_margin"],packed_margin=stats["packed","direct"]["ref_top1_margin"],
                    direct_margin=stats["packed","direct"]["candidate_top1_margin"],outcome=category))
    save_csv(out/"metrics.csv",rows);save_csv(out/"top1-attribution.csv",shifts)
    by_pair={}
    for a,b in (("llama","packed"),("llama","direct"),("packed","direct")):
        data=[r for r in rows if r["reference"]==a and r["candidate"]==b]
        by_pair[a+"-"+b]=dict(rows=len(data),passed=sum(r["verdict"]=="PASS" for r in data),
            exact_top1=sum(r.get("top1_agrees",0) for r in data),
            top10_set_equal=sum(r.get("top10_overlap")==10 for r in data),
            max_kl_nats=max((r["kl_ref_candidate_nats"] for r in data if "kl_ref_candidate_nats" in r),default=None),
            max_rms=max((r["rms_logits"] for r in data if "rms_logits" in r),default=None),
            max_abs=max((r["max_abs_logits"] for r in data if "max_abs_logits" in r),default=None))
    info=dict(verdict="PASS" if all(r["verdict"]=="PASS" for r in rows if r["reference"]=="llama") else "FAIL",
              documents=list(DOCS),native_screened=576*len(DOCS),selected_positions=sum(len(s["selected"]) for s in selected["documents"].values()),
              comparison=by_pair,attribution=Counter(r["outcome"] for r in shifts),
              by_phase={phase:Counter(r["outcome"] for r in shifts if r["phase"]==phase) for phase in ("prefix","decode")},
              gate_sha256=GATE_DIGEST,reference_selection_sha256=digest(ref/"selection.json"))
    write_json(out/"accuracy.json",info)
    return info

def timing(run,out):
    rows=load_rows(run/"timings.csv");expected=[(doc,i,o,a) for doc in DOCS for i,p in enumerate(orders(doc),1) for o,a in enumerate(p,1)]
    actual=[(r["document"],int(r["pair"]),int(r["order"]),r["arm"]) for r in rows]
    if actual!=expected or any(int(r["wall_ns"])<=0 for r in rows):raise ValueError("Timing coverage or order")
    summary=[]
    for doc in (*DOCS,"all"):
        data=[r for r in rows if doc=="all" or r["document"]==doc]
        arms={arm:[int(r["wall_ns"])/1e9 for r in data if r["arm"]==arm] for arm in ("packed","direct")}
        a,b=arms.values();n=len(a);d=[x-y for x,y in zip(a,b)]
        summary.append(dict(document=doc,pairs=n,packed_tok_s=n*512/sum(a),direct_tok_s=n*512/sum(b),speedup=sum(a)/sum(b),
                            mean_s_saved=statistics.mean(d),min_s_saved=min(d),max_s_saved=max(d),direct_wins=sum(v>0 for v in d)))
    save_csv(out/"timing-summary.csv",summary)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("ref",type=Path);p.add_argument("run",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();verdict=accuracy(a.ref,a.run,a.out)
    if (a.run/"timings.csv").exists():timing(a.run,a.out)
    print(json.dumps(verdict));raise SystemExit(0 if verdict["verdict"]=="PASS" else 1)
