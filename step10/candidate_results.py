"""Summarize paired real-checkpoint prompt routing after checking both candidate logit gates."""
import argparse,csv,json
from pathlib import Path
from statistics import median

def read(path):
    with path.open() as f: return list(csv.DictReader(f))
def write(path,data):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,data[0],lineterminator='\n');w.writeheader();w.writerows(data)
def score(src,out):
    for arm in ("llama","nnjava"):
        g=json.loads((src/("parity-"+arm)/"gate.json").read_text())
        if g["verdict"]!="PASS" or g["passing_positions"]!=9: raise ValueError("Candidate logits did not pass")
    rounds=read(src/"trials.csv")
    expected=[(r,j,a) for r,order in enumerate((("exact","direct"),("direct","exact"),("direct","exact"),("exact","direct"))) for j,a in enumerate(order)]
    if [(int(t["round"]),int(t["order"]),t["arm"]) for t in rounds]!=expected: raise ValueError("Unbalanced trials")
    steps=read(src/"steps.csv")
    if [(int(t["round"]),int(t["order"]),t["arm"],int(t["position"])) for t in steps]!=[
        (r,j,a,p) for r,j,a in expected for p in range(4096,4224)
    ] or any(int(t["wall_ns"])<=0 for t in steps): raise ValueError("Incomplete timed tokens")
    paired=[]; totals=[]
    for phase,k,n in (("prefill512","pp512_ns",512),("decode128","tg128_ns",128)):
        ratios=[]; wins=0;exact=direct=0
        for r in range(4):
            a={t["arm"]:int(t[k]) for t in rounds if int(t["round"])==r}
            if min(a.values())<=0: raise ValueError("Missing timing")
            exact+=a["exact"];direct+=a["direct"];wins+=int(a["direct"]<a["exact"])
            ratios.append(a["exact"]/a["direct"])
            paired.append(dict(phase=phase,round=r,exact_ms=a["exact"]/1e6,direct_ms=a["direct"]/1e6,speedup=ratios[-1]))
        totals.append(dict(phase=phase,exact_tok_s=4*n*1e9/exact,direct_tok_s=4*n*1e9/direct,aggregate_speedup=exact/direct,
                           min_speedup=min(ratios),median_speedup=median(ratios),max_speedup=max(ratios),direct_wins=wins,
                           paired_mean_ms_saved=(exact-direct)/4e6))
    out.mkdir(parents=True,exist_ok=True)
    write(out/"candidate-pairs.csv",paired);write(out/"candidate-summary.csv",totals)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('src',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();score(a.src,a.out)
