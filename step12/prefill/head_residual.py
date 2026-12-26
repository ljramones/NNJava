"""Split the two frozen top-token logit gaps at the input to the Q6_K vocabulary head."""
import argparse
import json
import math
import struct
import subprocess
from pathlib import Path

from reference import HERE, assert_lock, digest, pin, write_json
from java_build import build

# Token order is frozen from the native reference before any head-input capture.
PAIRS = {"legal": (388, 374, 33511), "technical": (102, 220, 578)}

def values(path, fmt, count):
    x = struct.unpack("<" + str(count) + fmt, path.read_bytes())
    if not all(map(math.isfinite, x)):
        raise ValueError(f"Non-finite values in {path}")
    return x

def score(a):
    out = a.out
    result = {}
    for doc, (pos, first, second) in PAIRS.items():
        vectors = {}
        measured = {}
        canonical = {}
        controls = {}
        for arm, kind in (("native","f"), ("packed","e")):
            root = out / arm
            ordinary = root / doc / "ordinary.f32"
            observed = root / doc / "observed.f32"
            stock = (a.sparse / doc / "single" if arm == "native" else a.nn / doc / "packed") / f"logits-{pos}.f32"
            controls[arm] = {label:digest(path) for label,path in (("ordinary",ordinary),("observer",observed),("prior",stock))}
            check = controls[arm]
            if len(set(check.values())) != 1:
                raise ValueError(f"{doc} {arm} observer or repeated ordinary output changed: {check}")
            logits = values(ordinary, "f", 128256)
            measured[arm] = logits[first] - logits[second]
            vectors[arm] = values(root / doc / ("result_norm.f32" if arm == "native" else "result_norm.f16"), kind, 4096)
        for token in (first, second):
            if (out / "native/weights" / f"{token}.f32").read_bytes() != (out / "packed/weights" / f"{token}.f32").read_bytes():
                raise ValueError(f"GGML and NNJava CPU decoders differ for head row {token}")
        w1, w2 = (values(out / "native/weights" / f"{token}.f32", "f", 4096) for token in (first,second))
        def gap(h):
            return math.fsum((a-b)*x for a,b,x in zip(w1,w2,h))
        for arm in vectors:
            canonical[arm] = gap(vectors[arm])
        rounded = struct.unpack("<4096e", struct.pack("<4096e",*vectors["native"]))
        hidden_change = canonical["packed"] - canonical["native"]
        head_error = {k:measured[k] - canonical[k] for k in measured}
        head_change = head_error["packed"] - head_error["native"]
        delta = measured["packed"] - measured["native"]
        if abs(hidden_change + head_change - delta) > 1e-12:
            raise ValueError("Residual decomposition did not close")
        dist = [p-n for p,n in zip(vectors["packed"],vectors["native"])]
        result[doc] = dict(position=pos,token_order=[first,second],measured_gaps=measured,canonical_gaps=canonical,
            same_hidden_round_native_to_half=gap(rounded),native_to_packed_gap_change=delta,
            contribution_from_changed_head_input=hidden_change,contribution_from_head_implementation=head_change,
            head_minus_canonical_by_engine=head_error,hidden_rms=math.sqrt(math.fsum(v*v for v in dist)/len(dist)),
            hidden_max_abs=max(map(abs,dist)),full_logit_control_hashes=controls,
            weight_rows={str(i):digest(out/"native/weights"/f"{i}.f32") for i in (first,second)})
    write_json(out/"decomposition.json",result)
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model","reference","nn","sparse","bin","gpu","out"):
        p.add_argument("--"+name, type=Path,required=True)
    a=p.parse_args()
    fd=assert_lock()
    a.out.mkdir(parents=True, exist_ok=False)
    sparse=json.loads((a.sparse/"summary.json").read_text())
    failed={(d,pos) for d,pos,_ in sparse["single-packed"]["failures"]}
    expected={(doc,p[0]) for doc,p in PAIRS.items()}
    if failed != expected:
        write_json(a.out/"skipped.json",{"single_output_packed_failures": sorted(failed), "expected":sorted(expected)})
        print("Skipped per frozen conditional",flush=True)
        return
    pinned=pin(a.model)
    cp=build(a.gpu.resolve(),a.out/"classes")
    def run(command,log):
        with (a.out/log).open("wb") as f:
            subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,),check=True)
    run([a.bin,a.model,HERE/"prompts",a.out/"native",a.reference,"head"],"native.log")
    if "offloaded 33/33 layers to GPU" not in (a.out/"native.log").read_text():
        raise ValueError("Missing full native offload")
    run(["java","--enable-native-access=ALL-UNNAMED","-Xmx9g","-cp",cp,"org.dynamisengine.nn.step10.HeadInputProbe",
         a.model,a.reference,a.out/"packed"],"java.log")
    write_json(a.out/"receipt.json",dict(checkpoint=pinned["checkpoint_sha256"],binary=digest(a.bin),
        reference=digest(a.reference/"selection.json"),sparse_summary=digest(a.sparse/"summary.json"),
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))
    print(json.dumps(score(a)),flush=True)
if __name__=="__main__":
    main()
