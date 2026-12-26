"""Validate Step 11 raw evidence and summarize paired ordinary wall times and real FFN microtimes."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
S10 = HERE.parent / "step10"
sys.path.insert(0, str(S10))
from score import POSITIONS, VOCAB, score
from paired import ARM_PAIRS, check_micro, read_rows

spec = importlib.util.spec_from_file_location("step11_controller", HERE / "run.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)

ARMS = ("stock", "shared")
ROLES = ("up", "gate")
START = 4096
STEPS = 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def quantile(values, probability):
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    i = int(index)
    return ordered[i] + (index - i) * (ordered[min(i + 1, len(ordered)-1)] - ordered[i])


def timing_stats(values):
    return dict(mean=statistics.mean(values), median=statistics.median(values),
                p10=quantile(values, .1), p90=quantile(values, .9), min=min(values), max=max(values))


def verify_agreement(run):
    frozen = S10 / "reference/frozen/tokens.csv"
    result = {}
    all_digests = {}
    with TemporaryDirectory() as temp:
        for arm in ARMS:
            path = run / arm
            dest = Path(temp) / arm
            summary = score(S10/"evidence/baseline/llama", path, frozen, dest)
            require(summary["verdict"] == "PASS" and summary["passing_positions"] == len(POSITIONS),
                    f"{arm} failed independent frozen llama.cpp gate")
            for name in ("positions.csv","gate.json"):
                require((dest/name).read_bytes() == (path/"agreement"/name).read_bytes(),
                        f"Stored {arm} gate evidence differs: {name}")
            metrics = read_rows(dest/"positions.csv")
            result[arm] = dict(pass_count=summary["passing_positions"],top1_matches=summary["top1_matches"],
                               top10_set_matches=sum(int(r["top10_overlap"]) == 10 for r in metrics),
                               worst_kl_nats=max(float(r["kl_ref_candidate_nats"]) for r in metrics),
                               worst_logit_rms=max(float(r["rms_logits"]) for r in metrics),
                               worst_abs_logit=max(float(r["max_abs_logits"]) for r in metrics))
            rows = read_rows(path/"decode-output-sha256.csv")
            require([int(r["position"]) for r in rows] == list(range(START, START+STEPS)),
                    f"Incomplete {arm} advancing logit inventory")
            digests = {}
            for row in rows:
                pos, value = int(row["position"]), row["sha256"]
                require(int(row["vocab"]) == VOCAB and len(bytes.fromhex(value)) == 32,
                        f"{arm} position {pos} malformed output digest")
                if pos in POSITIONS:
                    require(sha256((path/f"logits-{pos}.f32").read_bytes()).hexdigest() == value,
                            f"{arm} position {pos} digest differs from retained vector")
                digests[pos] = value
            all_digests[arm] = digests
            controller.check_roles(path, candidate=arm=="shared")
    require(all_digests["stock"] == all_digests["shared"], "Stock/shared logit digests differ")
    for pos in POSITIONS:
        require((run/"stock"/f"logits-{pos}.f32").read_bytes() == (run/"shared"/f"logits-{pos}.f32").read_bytes(),
                f"Stock/shared captured vectors differ at position {pos}")
    micro = run / "engine"
    check_micro(micro)
    rows = read_rows(micro/"micro-checks.csv")
    for role in ROLES:
        expected = {int(r["layer"]):r["expected_sha256"] for r in rows if r["arm"]=="stock" and r["role"]==role}
        for r in rows:
            if r["role"] == role:
                require(expected[int(r["layer"])] == r["observed_sha256"], f"{role} differs from stock FFN capture")
    return dict(by_arm=result,identical_full_logit_vectors_retained=len(POSITIONS),
                identical_advancing_full_logit_sha256=STEPS,ffn_bitchecked_outputs_per_role_per_arm=32*14336,
                confirmed_role_dispatches_per_arm=2*32*len(controller.POSITIONS))


def score_micro(run):
    rows = read_rows(run/"micro.csv")
    pairs = {}
    for row in rows:
        rnd, order = int(row["round"]), int(row["order"])
        arm, role = row["arm"], row["role"]
        require(1 <= rnd <= 12 and order in (0,1) and role in ROLES, "Invalid micro observation")
        role_order = int(row["role_order"])
        require(role_order in (0,1) and (ROLES if rnd % 2 else ROLES[::-1])[role_order] == role,
                "Unexpected role counterbalance")
        require(ARM_PAIRS[(rnd-1)%4][order] == arm and int(row["calls"]) == 32, "Unexpected micro arm order or count")
        key = (rnd,role,arm)
        require(key not in pairs,"Duplicate micro observation")
        wall,gpu = int(row["wall_ns"]),int(row["gpu_ns"])
        require(min(wall,gpu)>0,"Invalid micro timing")
        pairs[key] = {"wall":wall/32000, "gpu":gpu/32000}
    require(len(pairs) == 48,"Missing micro rows")
    output = {}
    for role in ROLES:
        values = {}
        for metric in ("gpu","wall"):
            records = []
            for rnd in range(1,13):
                a,b = [pairs[rnd,role,arm][metric] for arm in ARMS]
                records.append(dict(round=rnd,order="/".join(ARM_PAIRS[(rnd-1)%4]),
                                    stock_us_per_call=a,shared_us_per_call=b,saved_us_per_call=a-b))
            by_order = {}
            for arm_order in ("stock/shared","shared/stock"):
                subset = [r["saved_us_per_call"] for r in records if r["order"] == arm_order]
                by_order[arm_order] = timing_stats(subset)
            saved = [r["saved_us_per_call"] for r in records]
            values[metric] = dict(pairs=records,by_arm_us_per_call={a:timing_stats([r[a+"_us_per_call"] for r in records]) for a in ARMS},
                                  shared_wins=sum(s>0 for s in saved),saved_us_per_call=timing_stats(saved),
                                  saved_us_per_call_by_order=by_order)
        output[role] = values
    return output


def score_model(run):
    sweeps = read_rows(run/"trials.csv")
    steps = read_rows(run/"steps.csv")
    require(len(sweeps) == 8 and len(steps) == 8*STEPS, "Incomplete 128-step trajectory evidence")
    # Validate the logged execution order, token positions, boundary timings and paired design.
    trajectories = {}
    arm_values = {a:[] for a in ARMS}
    for index, row in enumerate(sweeps):
        rnd, order = divmod(index,2)
        arm = ARM_PAIRS[rnd][order]
        key = (rnd+1,order,arm)
        require(key == (int(row["round"]),int(row["order"]),row["arm"]), "Incorrect full-model counterbalance")
        subset = steps[index*STEPS:(index+1)*STEPS]
        token_times = []
        for pos, token in enumerate(subset,start=START):
            require(key == (int(token["round"]),int(token["order"]),token["arm"]) and int(token["position"])==pos,
                    "Unexpected token chronology")
            token_times.append(int(token["wall_ns"]))
        pp, tg = int(row["pp512_ns"]), int(row["tg128_ns"])
        require(min(pp,*token_times)>0 and tg >= sum(token_times), "Invalid trajectory clock")
        trajectories[rnd+1,arm] = dict(pp=pp,tg=tg)
        arm_values[arm].extend(t/1e6 for t in token_times)
    by_arm = {}
    for arm in ARMS:
        tg = [trajectories[r,arm]["tg"] for r in range(1,5)]
        pp = [trajectories[r,arm]["pp"] for r in range(1,5)]
        mean_token_ms = sum(tg)/(4*STEPS*1e6)
        by_arm[arm] = dict(aggregate_decode_tok_s=4*STEPS*1e9/sum(tg),aggregate_prefill_tok_s=4*512*1e9/sum(pp),
                           whole_trajectory_mean_ms_per_token=mean_token_ms,excess_ms_above_20=mean_token_ms-20,
                           isolated_token_wall_ms=timing_stats(arm_values[arm]))
    records = []
    for r in range(1,5):
        a,b = [trajectories[r,arm]["tg"]/(STEPS*1e6) for arm in ARMS]
        records.append(dict(round=r,order="/".join(ARM_PAIRS[r-1]),stock_ms_per_token=a,shared_ms_per_token=b,
                            stock_tok_s=1000/a,shared_tok_s=1000/b,saved_ms_per_token=a-b))
    diffs = [r["saved_ms_per_token"] for r in records]
    by_order = {order:statistics.mean(r["saved_ms_per_token"] for r in records if r["order"] == order)
                for order in ("stock/shared","shared/stock")}
    return dict(paired_trajectories=records,by_arm=by_arm,shared_trajectory_wins=sum(d>0 for d in diffs),
                saved_ms_per_token=timing_stats(diffs),saved_ms_per_token_by_order=by_order,
                aggregate_decode_speedup=by_arm["shared"]["aggregate_decode_tok_s"]/by_arm["stock"]["aggregate_decode_tok_s"],
                required_us_per_call_from_stock_to_50=max(0,by_arm["stock"]["excess_ms_above_20"])*1000/64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    evidence = args.trial.resolve()
    agreement = verify_agreement(evidence)
    micro = score_micro(evidence)
    model = score_model(evidence)
    estimated_ms = sum(micro[r]["gpu"]["saved_us_per_call"]["mean"] * 32 / 1000 for r in ROLES)
    result = dict(quantile_method="linear interpolation at (n-1)*p",arm_pairs=["/".join(p) for p in ARM_PAIRS],
                  agreement=agreement,full_model=model,micro=micro,micro_implied_saved_gpu_ms_for_64_calls=estimated_ms)
    encoded = json.dumps(result,indent=2,allow_nan=False)+"\n"
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(encoded)
    print(args.out, f"{model['by_arm']['stock']['aggregate_decode_tok_s']:.3f} -> {model['by_arm']['shared']['aggregate_decode_tok_s']:.3f} tok/s",
          f"{model['shared_trajectory_wins']}/4 trajectory wins; {estimated_ms:.4f} ms isolated GPU savings")


if __name__ == "__main__":
    main()
