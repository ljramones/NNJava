"""Run the pinned real-checkpoint comparison, gating all head-to-head timing on full-logit agreement."""
import argparse
from contextlib import ExitStack
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from java_build import build

HERE = Path(__file__).resolve().parent
MODEL_SHA = "667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29"
TOKEN_SHA = "739dd274ff9db7dd02db5f1133f29488846ac3ec1c967ea1c539279b84abab19"


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        h=hashlib.sha256()
        while data:=stream.read(8<<20):
            h.update(data)
        return h.hexdigest()


class Engine:
    def __init__(self, stack, args, log, lock):
        stderr=stack.enter_context(log.open("w"))
        self.process=subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                      text=True,bufsize=1,pass_fds=(lock,))
        stack.callback(self.close)
        self.response("ready")

    def response(self, expected):
        for line in self.process.stdout:
            s=line.strip()
            if s==expected or s.startswith(expected+" "):
                return s.split()
            if s:
                print("engine:",s[:250],flush=True)
        raise RuntimeError(f"Engine exited {self.process.wait()} before {expected}")

    def command(self,command):
        self.process.stdin.write(command+"\n")
        self.process.stdin.flush()
        return self.response("result "+command)

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write("quit\n")
                self.process.stdin.flush()
                self.process.wait(timeout=90)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        self.process.stdin.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=Path,required=True)
    p.add_argument("--ref",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--tokens",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    lock=int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    os.fstat(lock)
    if digest(args.model)!=MODEL_SHA or digest(args.tokens)!=TOKEN_SHA:
        raise ValueError("Checkpoint or input ID digest differs from the frozen protocol")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    attempt=out/("attempt-"+str(1+len(list(out.glob("attempt-*")))))
    attempt.mkdir()
    nn=attempt/"nnjava"
    ref=attempt/"llama"
    nn.mkdir()
    ref.mkdir()
    refs=[str(args.ref.resolve()),"capture",str(args.model.resolve()),str(args.tokens.resolve()),str(ref)]
    cp=build(args.gpu,attempt/"classes")
    java=["java","--enable-native-access=ALL-UNNAMED","-Xmx9g","-cp",cp,"org.dynamisengine.nn.step10.Main",
          "serve",str(args.model.resolve()),str(args.tokens.resolve()),str(nn)]
    metadata=dict(start=utc(),model_sha256=MODEL_SHA,token_sha256=TOKEN_SHA,
                  gpu_revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=args.gpu,text=True).strip(),
                  java_revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip(),
                  power=subprocess.check_output(["pmset","-g","custom"],text=True),
                  supply=subprocess.check_output(["pmset","-g","batt"],text=True),
                  os=subprocess.check_output(["sw_vers"],text=True), reference_binary_sha256=digest(args.ref))
    (attempt/"environment.json").write_text(json.dumps(metadata,indent=2)+"\n")
    thermal=attempt/"thermal"
    subprocess.run(["clang","-framework","Foundation",str(HERE/"thermal.m"),"-o",str(thermal)],check=True)
    def stage(label):
        print(utc(),label,flush=True)
        level=subprocess.check_output([thermal],text=True).strip()
        with (attempt/"events.txt").open("a") as events: print(utc(),label,"thermal="+level,file=events)
    stage("llama.cpp reference capture")
    with (attempt/"llama-capture.log").open("w") as log:
        subprocess.run(refs,stdout=log,stderr=log,check=True,pass_fds=(lock,))
    stage("load NNJava and capture logits")
    with ExitStack() as stack:
        begin=time.monotonic_ns()
        je=Engine(stack,java,attempt/"nnjava.log",lock)
        stage(f"NNJava process launch through ready {time.monotonic_ns()-begin} ns")
        je.command("capture")
        stage("compare full logits")
        subprocess.run([sys.executable,"-B",HERE/"score.py",ref,nn,"--tokens",args.tokens,"--out",attempt/"parity"],check=True)
    stage("start two fresh benchmark processes after the parity gate")
    with ExitStack() as stack:
        begin=time.monotonic_ns()
        je=Engine(stack,java,attempt/"nnjava-bench.log",lock)
        stage(f"NNJava benchmark process launch through ready {time.monotonic_ns()-begin} ns")
        refs[1]="bench"
        begin=time.monotonic_ns()
        le=Engine(stack,refs,attempt/"llama-bench.log",lock)
        stage(f"llama.cpp benchmark process launch through ready {time.monotonic_ns()-begin} ns")
        engines={"nnjava":je,"llama.cpp":le}
        with (attempt/"first-token.csv").open("w") as f:
            print("engine,wall_ns",file=f)
            for name,engine in engines.items():
                first=int(engine.command("first")[2])
                if first<=0: raise ValueError("Missing single-token timing")
                print(f"{name},{first}",file=f)
        stage("untimed warmup")
        for name in engines: engines[name].command("warm")
        with (attempt/"timings.csv").open("w",newline="") as f,(attempt/"tokens-timed.csv").open("w",newline="") as g:
            writer=csv.writer(f); tokens=csv.writer(g)
            writer.writerow(("round","order","engine","pp512_ns","tg128_ns"))
            tokens.writerow(("round","order","engine","step","position","ns"))
            for r,order in enumerate((("nnjava","llama.cpp"),("llama.cpp","nnjava"),("llama.cpp","nnjava"),("nnjava","llama.cpp"))):
                for j,name in enumerate(order):
                    stage(f"round {r} order {j} {name}")
                    v=list(map(int,engines[name].command("bench")[2:]))
                    if len(v)!=130 or min(v)<=0: raise ValueError(f"Invalid timing record for {name}")
                    writer.writerow((r,j,name,*v[:2])); f.flush()
                    for i,ns in enumerate(v[2:]): tokens.writerow((r,j,name,i,4096+i,ns))
                    g.flush()
        stage("separate NNJava profile")
        je.command("profile")
    stage("complete")


if __name__=="__main__":
    main()
