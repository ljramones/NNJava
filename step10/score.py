"""Compare complete teacher-forced logits and enforce the frozen Step 10 gate."""
import argparse
from array import array
import csv
from hashlib import sha256
import heapq
import json
import math
from pathlib import Path
import sys

POSITIONS = (0, 63, 64, 511, 4095, 4096, 4159, 4160, 4223)
VOCAB = 128256
TOKEN_COUNT = 4224
TOKEN_SHA256 = "739dd274ff9db7dd02db5f1133f29488846ac3ec1c967ea1c539279b84abab19"
GATE_DIGEST = "4c95137006e128cefd41a11753c1dc399dcc5825582ec8a94a3bf83ba56601b6"


def input_ids(path):
    with path.open(newline="", encoding="ascii") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["position", "input_token"]:
            raise ValueError(f"{path}: expected position,input_token")
        ids = []
        for expected, row in enumerate(reader):
            if int(row["position"]) != expected or set(row) != {"position", "input_token"}:
                raise ValueError(f"{path}: invalid sequence at {expected}")
            token = int(row["input_token"])
            if not 0 <= token < VOCAB:
                raise ValueError(f"{path}: token {token} outside vocabulary at {expected}")
            ids.append(token)
    if len(ids) != TOKEN_COUNT or ids[0] != 128000:
        raise ValueError(f"{path}: expected {TOKEN_COUNT} tokens starting with BOS 128000")
    return ids


def logits(path):
    raw = path.read_bytes()
    values = array("f")
    if values.itemsize != 4 or len(raw) != VOCAB * 4:
        raise ValueError(f"{path.name}: expected {VOCAB * 4} bytes, found {len(raw)}")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return values, sha256(raw).hexdigest()


def rank(logits, token):
    cutoff = logits[token]
    return 1 + sum(x > cutoff or (x == cutoff and i < token) for i, x in enumerate(logits))


def metrics(ref, candidate):
    finite_ref = sum(map(math.isfinite, ref))
    finite_candidate = sum(map(math.isfinite, candidate))
    result = dict(ref_finite=finite_ref, candidate_finite=finite_candidate)
    if finite_ref != VOCAB or finite_candidate != VOCAB:
        return dict(result, verdict="FAIL", failed_checks="finite")

    # nlargest is stable on ties: indices come from increasing vocabulary order.
    reference_top = heapq.nlargest(10, range(VOCAB), key=ref.__getitem__)
    candidate_top = heapq.nlargest(10, range(VOCAB), key=candidate.__getitem__)
    ref1, ref2 = reference_top[:2]
    cand1, cand2 = candidate_top[:2]
    ref_max = ref[ref1]
    cand_max = candidate[cand1]
    shifts = [y-x for x,y in zip(ref, candidate)]
    rms = math.sqrt(math.fsum(d*d for d in shifts) / VOCAB)
    max_id = max(range(VOCAB), key=lambda i: abs(shifts[i]))
    max_abs = abs(shifts[max_id])
    ref_exps = [math.exp(x-ref_max) for x in ref]
    ref_sum = math.fsum(ref_exps)
    cand_sum = math.fsum(math.exp(y-cand_max) for y in candidate)
    # Subtract maxima before computing log-normalizers and the expectation for shift invariance.
    kl = (math.fsum(e*((x-ref_max)-(y-cand_max)) for e,x,y in zip(ref_exps,ref,candidate)) / ref_sum
          + math.log(cand_sum) - math.log(ref_sum))
    if kl < -1.0e-12:
        raise ArithmeticError("KL divergence is negative beyond roundoff")
    kl = max(0.0, kl)
    ref_rank = rank(candidate, ref1)
    cand_rank = rank(ref, cand1)
    checks = (("rms", rms <= .15), ("max_abs", max_abs <= 1.0), ("kl_nats", kl <= .01),
              ("ref_top1_in_candidate_top5", ref_rank <= 5), ("candidate_top1_in_ref_top5", cand_rank <= 5))
    failed = [name for name, passed in checks if not passed]
    overlap = len(set(reference_top).intersection(candidate_top))
    return dict(result, rms_logits=rms, max_abs_logits=max_abs, max_abs_vocab_id=max_id, kl_ref_candidate_nats=kl,
                ref_top1=ref1, candidate_top1=cand1, top1_agrees=int(ref1 == cand1),
                ref_top1_margin=ref_max-ref[ref2], candidate_top1_margin=cand_max-candidate[cand2],
                ref_top1_candidate_rank=ref_rank, candidate_top1_ref_rank=cand_rank, top10_overlap=overlap,
                top10_jaccard=overlap/(20-overlap), ref_top10=" ".join(map(str,reference_top)),
                candidate_top10=" ".join(map(str,candidate_top)), failed_checks=" ".join(failed),
                verdict="FAIL" if failed else "PASS")


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def score(reference, candidate, frozen, out):
    out.mkdir(parents=True, exist_ok=True)
    gate = Path(__file__).resolve().with_name("logits-gate.md")
    token_paths = {"frozen":frozen, "reference":reference/"tokens.csv", "candidate":candidate/"tokens.csv"}
    summary = dict(verdict="INCOMPLETE", gate_sha256=GATE_DIGEST, positions=list(POSITIONS), vocab=VOCAB, token_count=TOKEN_COUNT)
    rows = []
    try:
        if sha256(gate.read_bytes()).hexdigest() != GATE_DIGEST:
            raise ValueError("Gate document differs from its frozen digest")
        if sha256(frozen.read_bytes()).hexdigest() != TOKEN_SHA256:
            raise ValueError("Frozen token file differs from the Step 10 inventory digest")
        ids = input_ids(frozen)
        for label, path in token_paths.items():
            consumed = input_ids(path)
            if consumed != ids:
                pos = next(i for i,(a,b) in enumerate(zip(consumed,ids)) if a!=b)
                raise ValueError(f"{label} token ID differs from frozen input at position {pos}")
        summary["token_file_sha256"] = {label:sha256(p.read_bytes()).hexdigest() for label,p in token_paths.items()}
        for pos in POSITIONS:
            name = f"logits-{pos}.f32"
            ref, ref_digest = logits(reference/name)
            alt, alt_digest = logits(candidate/name)
            rows.append(dict(position=pos, input_token=ids[pos], ref_logit_sha256=ref_digest,
                             candidate_logit_sha256=alt_digest, **metrics(ref, alt)))
        passed = all(r["verdict"]=="PASS" for r in rows)
        summary.update(verdict="PASS" if passed else "FAIL", finite_positions=sum("top1_agrees" in r for r in rows),
                       top1_matches=sum(r.get("top1_agrees",0) for r in rows),
                       passing_positions=sum(r["verdict"]=="PASS" for r in rows))
    except (OSError, ArithmeticError, ValueError) as err:
        summary["error"] = str(err)
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ["position","verdict"]
    tmp = out/"positions.csv.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out/"positions.csv")
    write_json(out/"gate.json", summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--tokens",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    report=score(a.reference,a.candidate,a.tokens,a.out)
    print(json.dumps(report,sort_keys=True))
    return {"PASS":0,"FAIL":1,"INCOMPLETE":2}[report["verdict"]]


if __name__=="__main__":
    sys.exit(main())
