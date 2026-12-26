"""Capture all native decisions under the serial GPU lock and seal the reference before NNJava runs."""
import argparse
import csv
import hashlib
import heapq
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STEP10 = HERE.parents[1] / "step10"
sys.path.insert(0, str(STEP10))
from score import logits
DOCS = ("narrative", "legal", "technical")
ANCHORS = {0, 63, 64, 511, 512, 543, 575}

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def load_rows(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

def assert_lock():
    fd = int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
    os.fstat(fd)
    return fd

def pin(model):
    pinned = json.loads((STEP10/"reference/frozen/source.json").read_text())
    files = {model: pinned["checkpoint_sha256"],
             Path("/opt/homebrew/opt/llama.cpp/lib/libllama.dylib"):pinned["libllama.dylib_sha256"],
             Path("/opt/homebrew/opt/ggml/libexec/libggml-metal.so"):pinned["libggml-metal.so_sha256"]}
    for path, wanted in files.items():
        if digest(path) != wanted: raise ValueError(f"Hash mismatch for {path}")
    return pinned

def seal(raw):
    docs = {}
    for doc in DOCS:
        here = raw/doc
        if (here/"tokens.csv").read_bytes() != (HERE/"prompts"/(doc+".csv")).read_bytes():
            raise ValueError(doc+" different input tokens")
        rows = load_rows(here/"margins.csv")
        if [int(r["position"]) for r in rows] != list(range(576)): raise ValueError(doc+" scan coverage")
        if any(not (0 <= float(r["margin"]) < 1e6 and 0 <= int(r["top1"]) < 128256 and 0 <= int(r["top2"]) < 128256 and r["top1"] != r["top2"]) for r in rows):
            raise ValueError(doc+" invalid margin")
        closest = lambda group: [int(r["position"]) for r in sorted(group,key=lambda r:(float(r["margin"]),int(r["position"])))[:4]]
        pre, suf = closest(rows[:512]), closest(rows[512:])
        selected = sorted(ANCHORS.union(pre,suf))
        inventory = load_rows(here/"logits.csv")
        if [int(r["position"]) for r in inventory] != selected: raise ValueError(doc+" selection mismatch")
        for pos in selected:
            x, _ = logits(here/f"logits-{pos}.f32")
            a,b = heapq.nlargest(2,range(len(x)),key=x.__getitem__)
            if a != int(rows[pos]["top1"]) or b != int(rows[pos]["top2"]) or abs((x[a]-x[b])-float(rows[pos]["margin"]))>1e-5:
                raise ValueError(doc+" reconstructed native margin mismatch")
        docs[doc] = dict(anchors=sorted(ANCHORS), near_prefix=pre, near_decode=suf, selected=selected,
                         input_sha256=digest(here/"tokens.csv"), text_sha256=digest(HERE/"prompts"/(doc+".txt")),
                         seals={f.name:digest(f) for f in sorted(here.iterdir()) if f.is_file()})
    return docs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",type=Path,required=True)
    p.add_argument("--bin",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();fd=assert_lock();pinned=pin(a.model)
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"native.log").open("wb") as log:
        subprocess.run([str(a.bin),str(a.model),str(HERE/"prompts"),str(a.out)],stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,),check=True)
    if "offloaded 33/33 layers to GPU" not in (a.out/"native.log").read_text(): raise ValueError("Metal offload not proven")
    docs=seal(a.out)
    write_json(a.out/"selection.json",dict(checkpoint=pinned["checkpoint_sha256"],documents=docs,native_binary=digest(a.bin),
             reference_revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))
    print("SEALED",[(k,v["selected"]) for k,v in docs.items()],flush=True)
if __name__=="__main__":main()
