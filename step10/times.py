"""Score four alternating matched, warm engine trials after the real-checkpoint logits pass."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median

from score import GATE_DIGEST, POSITIONS, TOKEN_SHA256, VOCAB

ENGINES = ("nnjava", "llama.cpp")
ORDERS = (ENGINES, ENGINES[::-1], ENGINES[::-1], ENGINES)
DECODE = 128
PREFILL = 512


def require(ok, why):
    if not ok:
        raise ValueError(why)


def percentile(values, q):
    ordered = sorted(values)
    x = q*(len(ordered)-1)
    i = int(x)
    return ordered[i] + (ordered[min(i+1,len(ordered)-1)]-ordered[i])*(x-i)


def data(path, fields):
    with path.open(newline="") as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames==fields, f"Invalid columns in {path}")
        return list(rows)


def seen(rows, key, val):
    require(key not in rows, f"Duplicate timing record for {key}")
    rows[key]=val


def save(out, name, rows):
    dest = out/(name+".csv")
    tmp = dest.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)


def score(timing_path, token_path, gate_path, out):
    gate = json.loads(gate_path.read_text())
    require(gate.get("verdict")=="PASS" and gate.get("passing_positions")==len(POSITIONS)
            and gate.get("finite_positions")==len(POSITIONS) and gate.get("positions")==list(POSITIONS)
            and gate.get("vocab")==VOCAB and gate.get("gate_sha256")==GATE_DIGEST
            and gate.get("token_file_sha256",{}).get("frozen")==TOKEN_SHA256,
            "All nine real-checkpoint full-vocabulary logit comparisons must pass first")
    raw_trials = data(timing_path, ["round","order","engine","pp512_ns","tg128_ns"])
    raw_tokens = data(token_path, ["round","order","engine","step","position","ns"])
    require(len(raw_trials)==8 and len(raw_tokens)==8*DECODE,"Expected eight complete trials")
    trials={}
    token_spans=defaultdict(dict)
    for r in raw_trials:
        key = (int(r["round"]),int(r["order"]),r["engine"])
        pp, tg = int(r["pp512_ns"]), int(r["tg128_ns"])
        require(min(pp,tg)>0,"Nonpositive trial time")
        seen(trials,key,(pp,tg))
    round_ids=sorted({k[0] for k in trials})
    order_ids=sorted({k[1] for k in trials})
    require(round_ids in ([0,1,2,3],[1,2,3,4]) and order_ids in ([0,1],[1,2]),"Invalid trial IDs")
    expected_keys = [(r,j,engine) for r,order in zip(round_ids,ORDERS)
                     for j,engine in zip(order_ids,order)]
    require(set(trials)==set(expected_keys),"Warm round order must be NNJava/llama, llama/NNJava, llama/NNJava, NNJava/llama")
    for r in raw_tokens:
        key=(int(r["round"]),int(r["order"]),r["engine"])
        step,pos,ns=int(r["step"]),int(r["position"]),int(r["ns"])
        require(key in trials and 0<=step<DECODE and pos==4096+step and ns>0,f"Invalid advancing token at {key}, {step=}, {pos=}")
        seen(token_spans[key],step,ns)
    require(all(len(token_spans[key])==DECODE for key in trials),"Unpaired or incomplete trajectory")

    per_trial=[]
    pair_trials=[]
    by_engine=defaultdict(list)
    by_round={}
    for key in expected_keys:
        r, order, engine=key
        pp,tg=trials[key]
        spans=[token_spans[key][i] for i in range(DECODE)]
        per_trial.append(dict(round=r,order=order,engine=engine,prefill_tokens=PREFILL,decode_tokens=DECODE,
                              prefill_ms=pp/1e6,prefill_tok_s=PREFILL*1e9/pp,decode_ms=tg/1e6,decode_tok_s=DECODE*1e9/tg,
                              decode_mean_outer_ms_per_token=tg/(DECODE*1e6),decode_inner_p50_ms=median(spans)/1e6,
                              decode_inner_p90_ms=percentile(spans,.9)/1e6,decode_outer_minus_inner_ms=(tg-sum(spans))/1e6))
        by_engine[engine].extend(spans)
        by_round[r,engine]=(pp,tg)
    for r in round_ids:
        n=by_round[r,ENGINES[0]]
        l=by_round[r,ENGINES[1]]
        for index,work in enumerate(("prefill512","decode128")):
            ns,ls=n[index],l[index]
            pair_trials.append(dict(round=r,first_engine=ORDERS[round_ids.index(r)][0],workload=work,nnjava_ms=ns/1e6,
                                    llama_ms=ls/1e6,nnjava_over_llama_time=ns/ls,nnjava_minus_llama_ms=(ns-ls)/1e6))
    paired_summary=[]
    for work in ("prefill512","decode128"):
        rs=[r for r in pair_trials if r["workload"]==work]
        ratios=[r["nnjava_over_llama_time"] for r in rs]
        paired_summary.append(dict(workload=work,rounds=len(ratios),nnjava_faster_rounds=sum(x<1 for x in ratios),
                                   aggregate_nnjava_over_llama_time=sum(r["nnjava_ms"] for r in rs)/sum(r["llama_ms"] for r in rs),
                                   paired_ratio_min=min(ratios),paired_ratio_p10=percentile(ratios,.1),paired_ratio_p50=median(ratios),
                                   paired_ratio_p90=percentile(ratios,.9),paired_ratio_max=max(ratios),
                                   mean_paired_delta_ms=fmean(r["nnjava_minus_llama_ms"] for r in rs)))
    arm=[]
    for engine in ENGINES:
        pp=sum(by_round[r,engine][0] for r in round_ids)
        tg=sum(by_round[r,engine][1] for r in round_ids)
        spans=by_engine[engine]
        arm.append(dict(engine=engine,rounds=4,prefill_tok_s=PREFILL*4*1e9/pp,decode_tok_s=len(spans)*1e9/tg,
                        timed_decode_tokens=len(spans),outer_mean_ms_per_token=tg/(len(spans)*1e6),
                        token_p50_ms=median(spans)/1e6,token_p90_ms=percentile(spans,.9)/1e6))
    out.mkdir(parents=True, exist_ok=True)
    for name,rows in (("trials",per_trial),("paired-trials",pair_trials),("paired-summary",paired_summary),("engines",arm)):
        save(out,name,rows)
    digests={name:sha256(p.read_bytes()).hexdigest() for name,p in
             (("logits_gate",gate_path),("trials",timing_path),("tokens",token_path))}
    (out/"timing-inputs.json").write_text(json.dumps(digests,indent=2)+"\n")
    return paired_summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("timings",type=Path)
    p.add_argument("tokens",type=Path)
    p.add_argument("--gate",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(score(a.timings,a.tokens,a.gate,a.out),indent=2))


if __name__=="__main__":
    main()
