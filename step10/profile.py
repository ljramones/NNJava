"""Summarize per-dispatch GPU timing and measure the overhead of enabling it on the same tokens."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean


def rows(path):
    with path.open() as f: return list(csv.DictReader(f))


def write(path,data):
    with path.open("w", newline="") as f:
        w=csv.DictWriter(f,data[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nn_outputs",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    inp,out=args.nn_outputs,args.out
    out.mkdir(parents=True,exist_ok=True)
    groups=[]
    overhead=[]
    for phase,stem,expected in (("prefill","prefill",{511}),("decode","profile",{4096,4159,4160,4223})):
        timed=defaultdict(dict)
        for row in rows(inp/(stem+"-spans.csv")):
            key=int(row["position"])
            traced=row["profiled"]=="true"
            if traced in timed[key]: raise ValueError("duplicate span")
            timed[key][traced]=int(row["wall_ns"]),int(row["gpu_ns"])
        if set(timed)!=expected or not all(set(a)=={False,True} for a in timed.values()): raise ValueError("missing trace control")
        bins=defaultdict(lambda:defaultdict(int))
        for r in rows(inp/(stem+"-stages.csv")):
            name=r["stage"].split("/")[0]
            pos=int(r["position"])
            ns=int(r["dispatch_sum_ns"])
            if ns<=0 or pos not in expected: raise ValueError("invalid dispatch duration")
            bins[name][pos]+=ns
        if not {"Q4K","Q6K","vocabulary","attention-kv"}<=bins.keys(): raise ValueError(f"incomplete GPU trace {bins.keys()}")
        for group,times in bins.items():
            if set(times)!=expected: raise ValueError(f"Missing stage {group}")
            groups.append(dict(phase=phase,stage=group,positions=len(expected),mean_gpu_ms=fmean(times.values())/1e6))
        for pos,arms in sorted(timed.items()):
            old_wall,old_gpu=arms[False]
            wall,gpu=arms[True]
            overhead.append(dict(phase=phase,position=pos,ordinary_wall_ms=old_wall/1e6,profiled_wall_ms=wall/1e6,
                                 wall_ratio=wall/old_wall,ordinary_gpu_ms=old_gpu/1e6,profiled_gpu_ms=gpu/1e6))
    write(out/"profile-groups.csv",groups)
    write(out/"profile-overhead.csv",overhead)
    print("Verified prompt and decode profile positions and both paired timing controls.")


if __name__=="__main__":
    main()
