"""Paired Step 11 measurements in one process, with the resident checkpoint and identical direct prefill."""
import csv
from pathlib import Path
from shutil import copy2

from score import POSITIONS, VOCAB, score

S10 = Path(__file__).resolve().parents[1] / "step10"
ARM_PAIRS = (("stock","shared"), ("shared","stock"), ("shared","stock"), ("stock","shared"))


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def validate_capture(engine, nn, out, ids, arm):
    engine.command(arm)
    engine.command("capture")
    dest = out / arm
    dest.mkdir()
    for name in ["tokens.csv","logits.csv","decode-output-sha256.csv"] + [f"logits-{p}.f32" for p in POSITIONS]:
        copy2(nn / name, dest / name)
    verdict = score(S10/"evidence/baseline/llama", dest, ids, dest/"agreement")
    if verdict["verdict"] != "PASS" or verdict["passing_positions"] != len(POSITIONS):
        raise ValueError(f"{arm}: {verdict}")
    rows = read_rows(dest/"decode-output-sha256.csv")
    if [int(r["position"]) for r in rows] != list(range(4096,4224)):
        raise ValueError(f"{arm}: missing advancing-token logit hashes")
    if any(int(r["vocab"]) != VOCAB or len(r["sha256"]) != 64 for r in rows):
        raise ValueError(f"{arm}: incomplete full-vocabulary digest")


def check_micro(nn):
    rows = read_rows(nn/"micro-checks.csv")
    keys = {(r["arm"], int(r["layer"]), r["role"]) for r in rows}
    if len(rows) != 128 or keys != {(a,i,r) for a in ("stock","shared") for i in range(32) for r in ("up","gate")}:
        raise ValueError("Missing FFN capture")
    if any(r["expected_sha256"] != r["observed_sha256"] or int(r["num_fp16"]) != 14336 for r in rows):
        raise ValueError("FFN output bytes differ")
    inputs = {}
    for r in rows:
        layer = int(r["layer"])
        if inputs.setdefault(layer,r["input_sha256"]) != r["input_sha256"]:
            raise ValueError("FFN input differs between arms or roles")
    if len(set(inputs.values())) != 32:
        raise ValueError("Expected a distinct real FFN activation at every layer")


def time_micro(engine, out, mark):
    with (out/"micro.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(("round","role","role_order","order","arm","calls","wall_ns","gpu_ns"))
        for index, pair in enumerate(ARM_PAIRS * 3):
            mark(f"micro pair {index+1}")
            roles = ("up","gate") if index % 2 == 0 else ("gate","up")
            for role_order, role in enumerate(roles):
                for order, arm in enumerate(pair):
                    engine.command(arm)
                    wall, gpu = map(int,engine.command("micro-" + role)[2:])
                    if min(wall,gpu) <= 0:
                        raise ValueError("Invalid micro timing")
                    w.writerow((index+1,role,role_order,order,arm,32,wall,gpu))
            f.flush()


def time_model(engine, out, mark, pairs=ARM_PAIRS):
    with (out/"trials.csv").open("w",newline="") as f, (out/"steps.csv").open("w",newline="") as s:
        trials, steps = csv.writer(f), csv.writer(s)
        trials.writerow(("round","order","arm","pp512_ns","tg128_ns"))
        steps.writerow(("round","order","arm","position","wall_ns"))
        for index,pair in enumerate(pairs):
            for order,arm in enumerate(pair):
                mark(f"model pair {index+1} arm {arm}")
                engine.command(arm)
                prefill,decode,*values = map(int,engine.command("bench")[2:])
                if len(values) != 128 or min(prefill,*values) <= 0 or sum(values) > decode:
                    raise ValueError("Incomplete model timing")
                trials.writerow((index+1,order,arm,prefill,decode))
                steps.writerows((index+1,order,arm,pos,t) for pos,t in enumerate(values,start=4096))
                f.flush()
                s.flush()


def run_trial(engine, nn, out, ids, mark, check_roles):
    for arm in ("stock","shared"):
        mark("capture "+arm)
        validate_capture(engine,nn,out,ids,arm)
    for name in ["tokens.csv","decode-output-sha256.csv"] + [f"logits-{p}.f32" for p in POSITIONS]:
        if (out/"stock"/name).read_bytes() != (out/"shared"/name).read_bytes():
            raise ValueError(f"Candidate differs from stock: {name}")
    for arm in ("stock","shared"):
        mark("confirm dispatch labels "+arm)
        engine.command(arm)
        engine.command("roles")
        check_roles(nn,candidate=arm=="shared")
        for name in ("role-spans.csv","role-stages.csv"):
            copy2(nn/name,out/arm/name)
    mark("capture real FFN activations and check both epilogues")
    engine.command("ffn")
    check_micro(nn)
    for arm in ("stock","shared"):
        engine.command(arm)
        for role in ("up","gate"):
            engine.command("micro-"+role)
    time_micro(engine,out,mark)
    for arm in ("stock","shared"):
        mark("warm "+arm)
        engine.command(arm)
        engine.command("warm")
    time_model(engine,out,mark)
