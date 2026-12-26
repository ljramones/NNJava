"""Run Step 12 stock dependent FFN pairs versus fusion under the exclusive device lock."""
import argparse
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

from metrics import ARMS, ROOT, S10, agreement, check_ffn, check_traces, order, summarize
from java_build import build
from paired import time_model, validate_capture
from run import Engine, MODEL_SHA, TOKEN_SHA, digest, utc


def measure(engine, out, mark, pairs):
    nn=out/"engine"
    mark("capture distinct stock FFN activations and check both pair implementations")
    engine.command("ffn-pair")
    check_ffn(out)
    for arm in ARMS:
        mark("frozen logit capture "+arm)
        validate_capture(engine,nn,out,S10/"reference/frozen/tokens.csv",arm)
    agreement(out)
    for arm in ARMS:
        mark("check ordinary graph dispatches "+arm)
        engine.command(arm)
        engine.command("roles")
        for name in ("role-stages.csv","role-spans.csv"):
            shutil.copy2(nn/name,out/arm/name)
    check_traces(out)
    for arm in ARMS:
        engine.command(arm)
        engine.command("micro-pair")
    mark("twelve alternating dependent pair microbenchmarks")
    with (out/"micro.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("round","order","arm","layer_pairs","wall_ns","gpu_ns"))
        for i,pair in enumerate(pairs*3,1):
            for slot,arm in enumerate(pair):
                engine.command(arm)
                wall,gpu=map(int,engine.command("micro-pair")[2:])
                if min(wall,gpu)<=0:
                    raise ValueError("Invalid dependent pair timing")
                writer.writerow((i,slot,arm,32,wall,gpu))
            stream.flush()
    for arm in pairs[0]:
        mark("ordinary 128-step warmup "+arm)
        engine.command(arm)
        engine.command("warm")
    time_model(engine,out,mark,pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mirror",action="store_true",help="Reverse every stock/fused pair inside a fresh JVM")
    a=p.parse_args()
    lock=int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    os.fstat(lock)
    frozen=S10/"reference/frozen/tokens.csv"
    if digest(a.model)!=MODEL_SHA or digest(frozen)!=TOKEN_SHA:
        raise ValueError("Unexpected checkpoint or input IDs")
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    gpu=a.gpu.resolve()
    classes=out/"classes"
    cp=build(gpu,classes)
    subprocess.run(["javac","--release","25","-cp",cp,"-d",classes,ROOT/"step12/FusionMain.java"],check=True)
    nn=out/"engine"
    java=["java","--enable-native-access=ALL-UNNAMED","-Xmx9g","-Dnnjava.step10.allowFp16Reconstruction=true",
          "-Dnnjava.step11.roleTracing=true","-cp",cp,"org.dynamisengine.nn.step10.FusionMain",
          "serve",str(a.model.resolve()),str(frozen),str(nn)]
    info=dict(started=utc(),mirror=a.mirror,order=order(a.mirror),model_sha256=MODEL_SHA,tokens_sha256=TOKEN_SHA,
              java=java,power=subprocess.check_output(["pmset","-g","custom"],text=True),
              supply=subprocess.check_output(["pmset","-g","batt"],text=True))
    for label,repo in (("gpu",gpu),("nnjava",ROOT)):
        info[label+"_revision"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
        dirty=subprocess.check_output(["git","status","--short","--untracked-files=no"],cwd=repo,text=True)
        if dirty:
            raise ValueError(f"{label} tracked source changed before collection: {dirty}")
    (out/"metadata.json").write_text(json.dumps(info,indent=2)+"\n")
    thermal=out/"thermal"
    subprocess.run(["clang","-framework","Foundation",S10/"thermal.m","-o",thermal],check=True)
    def mark(event):
        line=f"{utc()} {event} thermal="+subprocess.check_output([thermal],text=True).strip()
        print(line,flush=True)
        with (out/"events.txt").open("a") as f:
            print(line,file=f)
    with ExitStack() as stack:
        mark("load model")
        engine=Engine(stack,java,out/"engine.log",lock)
        if engine.command("direct")!=["result","direct","224"]:
            raise ValueError("Expected the same 224 eligible prefill products")
        measure(engine,out,mark,order(a.mirror))
    result=summarize(out)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    mark("completed reverse-order trial" if a.mirror else "completed initial trial")


if __name__=="__main__":
    main()
