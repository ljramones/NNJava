"""Step 11 role attribution and gate for the real Llama 3.1 8B checkpoint."""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S10 = ROOT / "step10"
sys.path.insert(0, str(S10))
from java_build import build
from run import Engine, MODEL_SHA, TOKEN_SHA, digest, utc

POSITIONS = (4096, 4159, 4160, 4223)
CANDIDATE_LABEL = "qgemm.skinny.q4k.shared-sums"


def check_roles(folder, candidate=False):
    with (folder / "role-spans.csv").open() as f:
        spans = list(csv.DictReader(f))
    expected = {(p, pos, str((p + i) % 2 == 1).lower()) for p in range(2) for i, pos in enumerate(POSITIONS)}
    actual = {(int(r["pass"]), int(r["position"]), r["profiled"]) for r in spans}
    if len(spans) != 8 or expected != actual or any(int(r["wall_ns"]) <= 0 or int(r["gpu_ns"]) <= 0 for r in spans):
        raise ValueError("Missing checked traced and ordinary control spans")
    with (folder / "role-stages.csv").open() as f:
        rows = list(csv.DictReader(f))
    role_counts = Counter()
    for r in rows:
        pos = int(r["position"])
        if (int(r["pass"]), pos, "true") not in expected or int(r["dispatch_sum_ns"]) <= 0 or int(r["calls"]) <= 0:
            raise ValueError("Unexpected profile dispatch")
        stage = r["stage"]
        if stage.endswith("/" + CANDIDATE_LABEL) and stage not in {"Q4K/ffn_up/" + CANDIDATE_LABEL, "Q4K/ffn_gate/" + CANDIDATE_LABEL}:
            raise ValueError(f"Candidate selected outside the two measured roles: {stage}")
        for role in ("ffn_up", "ffn_gate"):
            if stage.startswith("Q4K/" + role + "/"):
                required = CANDIDATE_LABEL if candidate else "qgemm.skinny"
                if stage.split("/")[-1] != required:
                    raise ValueError(f"Unexpected {role} kernel label {stage}")
                role_counts[pos,role] += int(r["calls"])
    if role_counts != {(p, r):32 for p in POSITIONS for r in ("ffn_up","ffn_gate")}:
        raise ValueError("Missing role coverage")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("profile", "trial"))
    ap.add_argument("--gpu", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lock = int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    os.fstat(lock)
    ids = S10 / "reference/frozen/tokens.csv"
    if digest(a.model) != MODEL_SHA or digest(ids) != TOKEN_SHA:
        raise ValueError("Checkpoint or token IDs differ")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    nn = out / "engine"
    cp = build(a.gpu.resolve(), out / "classes")
    java = ["java", "--enable-native-access=ALL-UNNAMED", "-Xmx9g", "-Dnnjava.step10.allowFp16Reconstruction=true",
            "-Dnnjava.step11.roleTracing=true", "-cp", cp, "org.dynamisengine.nn.step10.Main", "serve",
            str(a.model.resolve()), str(ids), str(nn)]
    source = {}
    for name, repo in (("nnjava",ROOT), ("gpu",a.gpu)):
        source[name+"_revision"] = subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
        source[name+"_tracked_dirty"] = subprocess.check_output(["git","status","--short","--untracked-files=no"],cwd=repo,text=True)
    source.update(model_sha256=MODEL_SHA,tokens_sha256=TOKEN_SHA,start=utc(),jvm=java,
                  supply=subprocess.check_output(["pmset","-g","batt"],text=True),
                  power=subprocess.check_output(["pmset","-g","custom"],text=True))
    (out/"metadata.json").write_text(json.dumps(source,indent=2)+"\n")
    thermal = out / "thermal"
    subprocess.run(["clang","-framework","Foundation",S10/"thermal.m","-o",thermal],check=True)
    def mark(event):
        level = subprocess.check_output([thermal],text=True).strip()
        print(utc(),event,"thermal="+level,flush=True)
        with (out/"events.txt").open("a") as f:
            print(utc(),event,"thermal="+level,file=f)
    with ExitStack() as stack:
        mark("load model")
        engine = Engine(stack,java,out/"engine.log",lock)
        if engine.command("direct") != ["result","direct","224"]:
            raise ValueError("Expected all 224 prefill matrices to qualify")
        if a.stage == "profile":
            mark("warm")
            engine.command("warm")
            mark("roles")
            engine.command("roles")
            check_roles(nn)
        else:
            from paired import run_trial
            run_trial(engine, nn, out, ids, mark, check_roles)
    mark("completed "+a.stage)


if __name__ == "__main__":
    main()
