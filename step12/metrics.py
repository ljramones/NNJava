"""Offline checks and trajectory-level analysis for the Step 12 fusion trial."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median, quantiles
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
S10 = ROOT / "step10"
sys.path.insert(0, str(ROOT / "step11"))
sys.path.insert(0, str(S10))
from paired import read_rows
from score import POSITIONS, VOCAB, score

ARMS = ("stock", "fused")
TRACE_POSITIONS = (4096, 4159, 4160, 4223)
FUSED = "Q4K/ffn_up_gate/qgemm.skinny.q4k.fused-up-gate"
UP = "Q4K/ffn_up/qgemm.skinny"
GATE = "Q4K/ffn_gate/qgemm.skinny"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def order(mirror):
    a, b = ARMS[::-1] if mirror else ARMS
    return ((a,b), (b,a), (b,a), (a,b))


def check_labels(path, arm):
    spans = read_rows(path / "role-spans.csv")
    expected = {(p, pos, str((p+i)%2==1).lower()) for p in range(2) for i,pos in enumerate(TRACE_POSITIONS)}
    require(len(spans) == len(expected) and
            {(int(r["pass"]), int(r["position"]),r["profiled"]) for r in spans} == expected, "Missing trace controls")
    require(all(min(int(r["gpu_ns"]),int(r["wall_ns"]))>0 for r in spans), "Invalid trace control time")
    counts = defaultdict(Counter)
    for r in read_rows(path / "role-stages.csv"):
        pos, stage = int(r["position"]), r["stage"]
        require((int(r["pass"]), pos, "true") in expected, "Unrequested trace sample")
        require(int(r["dispatch_sum_ns"])>0 and int(r["calls"])>0, "Invalid hardware timestamp")
        if "fused-up-gate" in stage or stage.startswith(("Q4K/ffn_up","Q4K/ffn_gate")):
            require(stage in (UP,GATE,FUSED), f"Unexpected FFN pipeline {stage}")
        counts[pos][stage] += int(r["calls"])
    expected_roles = {UP:32,GATE:32} if arm == "stock" else {FUSED:32}
    for pos in TRACE_POSITIONS:
        observed = {stage:n for stage, n in counts[pos].items() if stage in (UP,GATE,FUSED)}
        require(observed == expected_roles, f"Wrong {arm} route at {pos}: {observed}")
    return counts


def check_traces(run):
    counts = {a:check_labels(run/a,a) for a in ARMS}
    totals = []
    for p in TRACE_POSITIONS:
        a, b = counts["stock"][p], counts["fused"][p]
        require(a - b == Counter({UP:32,GATE:32}) and b - a == Counter({FUSED:32}),
                f"Another model pipeline changed at {p}")
        totals.append({"position":p,"stock_dispatches":a.total(),"fused_dispatches":b.total()})
    return totals


def check_ffn(run):
    rows = read_rows(run/"engine/micro-checks.csv")
    by_key = {(r["arm"],int(r["layer"])):r for r in rows}
    require(len(rows)==64 and set(by_key)=={(a,i) for a in ARMS for i in range(32)}, "Missing per-layer FFN check")
    inputs = set()
    for i in range(32):
        ref = by_key["stock",i]
        inputs.add(ref["input_sha256"])
        for arm in ARMS:
            r = by_key[arm,i]
            require(r["role"]=="gate" and int(r["num_fp16"])==14336 and len(bytes.fromhex(r["observed_sha256"]))==32 and
                    r["expected_sha256"] == ref["expected_sha256"] == r["observed_sha256"] and
                    r["input_sha256"] == ref["input_sha256"], f"{arm} FFN mismatch at layer {i}")
    require(len(inputs)==32,"Missing distinct layer activations")
    return 32*14336


def agreement(run):
    frozen = S10 / "reference/frozen/tokens.csv"
    result = {}
    with TemporaryDirectory() as tmp:
        for arm in ARMS:
            p = run / arm
            dest = Path(tmp) / arm
            gate = score(S10/"evidence/baseline/llama",p,frozen,dest)
            require(gate["verdict"]=="PASS" and gate["passing_positions"]==len(POSITIONS), f"{arm} frozen logit gate")
            for f in ("positions.csv","gate.json"):
                require((dest/f).read_bytes()==(p/"agreement"/f).read_bytes(), f"{arm}: archived gate differs")
            metrics = read_rows(dest/"positions.csv")
            result[arm] = dict(top1_matches=gate["top1_matches"], top10_set_matches=sum(int(r["top10_overlap"])==10 for r in metrics),
                               max_kl=max(float(r["kl_ref_candidate_nats"]) for r in metrics),
                               worst_logit_rms=max(float(r["rms_logits"]) for r in metrics),
                               max_abs_logit=max(float(r["max_abs_logits"]) for r in metrics))
            hashes=read_rows(p/"decode-output-sha256.csv")
            require([int(r["position"]) for r in hashes]==list(range(4096,4224)) and
                    all(int(r["vocab"])==VOCAB and len(bytes.fromhex(r["sha256"]))==32 for r in hashes),
                    "Invalid full-logit inventory")
            for pos in set(POSITIONS).intersection(range(4096,4224)):
                require(sha256((p/f"logits-{pos}.f32").read_bytes()).hexdigest()==hashes[pos-4096]["sha256"],
                        "Captured vector digest differs")
    for name in ["tokens.csv","decode-output-sha256.csv"]+[f"logits-{pos}.f32" for pos in POSITIONS]:
        require((run/"stock"/name).read_bytes()==(run/"fused"/name).read_bytes(), f"Stock and fused differ: {name}")
    return dict(by_arm=result, identical_retained_vectors=len(POSITIONS),identical_advancing_vectors=128)


def summarize(run):
    config=json.loads((run/"metadata.json").read_text())
    pairs=order(config["mirror"])
    proof=agreement(run)
    trace=check_traces(run)
    checked=check_ffn(run)
    micros=read_rows(run/"micro.csv")
    require(len(micros)==24, "Missing micro pairs")
    per_metric={}
    for metric in ("gpu_ns","wall_ns"):
        by_arm=defaultdict(list)
        for idx,row in enumerate(micros):
            r,slot=divmod(idx,2)
            arm=pairs[r%4][slot]
            require((int(row["round"]),int(row["order"]),row["arm"])==(r+1,slot,arm), "Micro order")
            require(int(row["layer_pairs"])==32 and int(row[metric])>0,"Invalid micro timing")
            by_arm[arm].append(int(row[metric])/32e3)
        diffs=[a-b for a,b in zip(by_arm["stock"],by_arm["fused"],strict=True)]
        per_metric[metric]=dict(mean_us_per_layer_pair={a:mean(v) for a,v in by_arm.items()},
                paired_saved_us_per_layer=diffs,mean_saved_us_per_layer=mean(diffs),fused_wins=sum(d>0 for d in diffs),
                by_first_arm_saved_us={a:mean(d for i,d in enumerate(diffs) if pairs[i%4][0]==a) for a in ARMS})
    trials=read_rows(run/"trials.csv")
    steps=read_rows(run/"steps.csv")
    require(len(trials)==8 and len(steps)==1024, "Incomplete ordinary trajectory evidence")
    all_ms=defaultdict(list)
    tg=defaultdict(list)
    pp=defaultdict(list)
    for i,row in enumerate(trials):
        r,slot=divmod(i,2)
        arm=pairs[r][slot]
        expected=(r+1,slot,arm)
        def key(entry):
            return int(entry["round"]),int(entry["order"]),entry["arm"]
        require(key(row)==expected, "Model arm order")
        subset=steps[i*128:(i+1)*128]
        require(all(key(x)==expected and int(x["position"])==4096+j for j,x in enumerate(subset)), "Token order")
        times=[int(x["wall_ns"]) for x in subset]
        t,p=int(row["tg128_ns"]),int(row["pp512_ns"])
        require(min(times)>0 and p>0 and t>=sum(times), "Invalid whole-model timing")
        all_ms[arm].extend(v/1e6 for v in times)
        tg[arm].append(t); pp[arm].append(p)
    arms={}
    for a in ARMS:
        q=quantiles(all_ms[a],n=10,method="inclusive")
        arms[a]=dict(mean_ms_per_token=sum(tg[a])/512e6,decode_tok_s=512e9/sum(tg[a]),prefill_tok_s=2048e9/sum(pp[a]),
                     p10_ms=q[0],median_ms=median(all_ms[a]),p90_ms=q[-1])
    paired=[]
    for i,(s,f) in enumerate(zip(tg["stock"],tg["fused"],strict=True)):
        paired.append(dict(round=i+1,first_arm=pairs[i][0],stock_ms=s/128e6,fused_ms=f/128e6,saved_ms_per_token=(s-f)/128e6))
    diffs=[p["saved_ms_per_token"] for p in paired]
    model=dict(by_arm=arms,paired_trajectories=paired,mean_saved_ms_per_token=mean(diffs),fused_wins=sum(d>0 for d in diffs),
               by_first_arm_saved_ms={a:mean(p["saved_ms_per_token"] for p in paired if p["first_arm"]==a) for a in ARMS})
    return dict(agreement=proof,model_dispatches=trace,gated_fp16_elements_checked_per_arm=checked,micro=per_metric,model=model,
                implied_gpu_saving_ms_per_token=per_metric["gpu_ns"]["mean_saved_us_per_layer"]*32/1000)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.run),indent=2,allow_nan=False)+"\n")
