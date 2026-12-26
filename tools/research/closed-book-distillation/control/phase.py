"""Dispatch only the frozen hardware phases, and require development gates before fitting."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "control"
OUT = ROOT / "runs"
DATA = ROOT / "data"
def read(path):
    return json.loads(path.read_text())
def main():
    phase = sys.argv[1]
    conf = read(CONTROL / "method.json")
    paths = read(CONTROL / "paths.json")
    def path(key):
        return str(ROOT / paths[key])
    args = ["--out", str(OUT / phase), "--cap", str(conf["response_cap"]), "--lr", str(conf["learning_rate"]), "--threshold", str(conf["threshold_nats"])]
    if phase.startswith("bridge-"):
        args[3] = "8"
        args += ["--input", str(CONTROL / "bridge.jsonl"), "--mode", phase.split("-")[1]]
    elif phase in ("dev-parent", "dev-source"):
        args += ["--input", path("dev"), "--mode", "student" if phase == "dev-parent" else "source"]
    elif phase == "dev-train":
        args += ["--probe-after"]
        args += ["--input", str(CONTROL / "chosen-development.jsonl"), "--mode", "train", "--arm", "ordinary", "--epochs", str(conf["dev_canary_updates"]), "--short-quota", str(conf["dev_canary_quota"]), "--long-quota", str(conf["dev_canary_quota"])]
    elif phase in ("dev-reload","dev-verify"):
        args += ["--input", str(CONTROL / "chosen-development.jsonl"), "--mode", "student", "--load", str(OUT / "dev-train/adapter.bin")]
    elif phase.startswith("train-"):
        assert read(CONTROL / "development-gate.json")["pass"]
        assert (CONTROL / "freeze.json").exists()
        args += ["--input", path("train"), "--mode", "train", "--arm", phase.split("-")[1], "--epochs", str(conf["epochs"]), "--short-quota", str(conf["short_quota"]), "--long-quota", str(conf["long_quota"])]
    elif phase.startswith("cold-"):
        assert read(CONTROL / "training-gate.json")["pass"]
        key = read(CONTROL / "unblinding.json")[phase]
        args += ["--input", path("eval"), "--mode", "student"]
        if key != "parent":
            args += ["--load", str(OUT / ("train-" + key) / "adapter.bin")]
    else:
        raise ValueError(phase)
    limit = conf["train_arm_seconds_ceiling"] if phase.startswith("train-") else conf["evaluation_arm_seconds_ceiling"]
    fd = int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    OUT.mkdir(exist_ok=True)
    argv = [sys.executable, "-B", str(ROOT / "model/phase.py"), *args]
    print(json.dumps(argv), flush=True)
    os.execv("/usr/bin/python3", ["/usr/bin/python3", "-B", str(CONTROL / "limit.py"), str(limit), *argv])
if __name__ == "__main__":
    main()
