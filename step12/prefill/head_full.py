"""CPU-only common Q6_K head replay at every vocabulary row for the two observed divergences."""
import argparse
import json
import struct
import subprocess
from pathlib import Path
from reference import HERE, assert_lock, digest, pin, write_json
from head_residual import PAIRS, values
from score import logits, metrics
from score_prefill import save_csv

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","bin","head","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();fd=assert_lock();pinned=pin(a.model)
    frozen=json.loads((a.head/"decomposition.json").read_text())
    a.out.mkdir(parents=True,exist_ok=False)
    inputs=a.out/"inputs";inputs.mkdir()
    for doc in PAIRS:
        for arm,kind in (("native","f"),("packed","e")):
            raw=a.head/arm/doc/("result_norm.f32" if arm=="native" else "result_norm.f16")
            x=values(raw,kind,4096)
            (inputs/f"{doc}-{arm}.f32").write_bytes(struct.pack("<4096f",*x))
            ordinary=a.head/arm/doc/"ordinary.f32"
            if digest(ordinary)!=frozen[doc]["full_logit_control_hashes"][arm]["ordinary"]:
                raise ValueError("Head capture changed")
    subprocess.run([a.bin,a.model,inputs,a.out/"canonical"],pass_fds=(fd,),check=True)
    rows=[]
    for doc,(pos,first,second) in PAIRS.items():
        data={}
        for arm in ("native","packed"):
            cpu=a.out/"canonical"/f"{doc}-{arm}.f32"
            actual=a.head/arm/doc/"ordinary.f32"
            data[arm]=logits(actual);data["common-"+arm]=logits(cpu)
            x=data["common-"+arm][0];gap=x[first]-x[second]
            # Prior gap is computed without rounding individual double-precision logits to F32.
            if abs(gap-frozen[doc]["canonical_gaps"][arm])>1e-5:
                raise ValueError("Common full head disagrees with accurately summed two-row witness")
        for src,dst in (("native","packed"),("common-native","common-packed"),
                        ("native","common-native"),("packed","common-packed")):
            x,hx=data[src];y,hy=data[dst]
            rows.append(dict(document=doc,position=pos,reference=src,candidate=dst,
                             reference_sha256=hx,candidate_sha256=hy,**metrics(x,y)))
    save_csv(a.out/"comparisons.csv",rows)
    write_json(a.out/"receipt.json",dict(checkpoint=pinned["checkpoint_sha256"],binary=digest(a.bin),
        ggml_base=digest(Path("/opt/homebrew/opt/ggml/lib/libggml-base.dylib")),
        residuals=digest(a.head/"decomposition.json"),input_sha256={f.name:digest(f) for f in sorted(inputs.iterdir())},
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))
    print(json.dumps([{k:v for k,v in row.items() if k in ("document","reference","candidate","kl_ref_candidate_nats","max_abs_logits","verdict")} for row in rows]))
if __name__=="__main__":
    main()
