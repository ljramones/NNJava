"""Select the learning rule, freeze it, then run matched contests through the host lock queue."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTROL = ROOT / "control"
DATA = ROOT / "data"
RUNS = ROOT / "runs"
sys.path.insert(0,str(CONTROL))
import jobs

RULES = ("parent","later")
CONTENDERS = ("fixed-learner","successor","fixed-search")
def read(p):
    return json.loads(p.read_text())
def records(p):
    return [json.loads(v) for v in p.read_text().splitlines() if v.strip()]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".writing")
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")
    tmp.replace(p)
def now():
    return datetime.now(timezone.utc).isoformat()
def by_pair(g):
    return {(r["document_pair"],r["task"]):r for r in g["pairs"]}
def difference(candidate, baseline):
    a,b=by_pair(candidate),by_pair(baseline)
    assert a.keys()==b.keys()
    positive={};gained=[];lost=[]
    for k in sorted(a):
        diff=int(a[k]["complete"])-int(b[k]["complete"])
        if diff:
            (gained if diff>0 else lost).append(list(k))
        positive[k[0]]=positive.get(k[0],0)+diff
    def delta(field):
        return sum(int(a[k][field]) - int(b[k][field]) for k in a if a[k][field] is not None)
    ra={r["id"]:r["correct"] for r in candidate["retention"]}
    rb={r["id"]:r["correct"] for r in baseline["retention"]}
    assert ra.keys()==rb.keys()
    return dict(complete=delta("complete"),first=delta("first_correct"),later=delta("later_correct"),
                neighbor=delta("neighbor_correct"),gained=gained,lost=lost,document_delta=positive,
                retention_lost=[k for k in rb if rb[k] and not ra[k]],
                retention_gained=[k for k in rb if ra[k] and not rb[k]])
def promote(d):
    return (d["complete"]>=2 and sum(v>0 for v in d["document_delta"].values())>=2
            and d["later"]>0 and d["neighbor"]>=0 and not d["retention_lost"])
def keep(d):
    return (d["complete"]>0 or d["complete"]==0 and d["later"]>0) and d["neighbor"]>=0 and not d["retention_lost"]
def schedule_for(winner):
    assert winner in RULES
    return {"fixed-learner":["parent","parent"],"fixed-search":["parent","later"],
            "successor":[winner,next(k for k in RULES if k!=winner)]}
def schedule_input(split):
    source=DATA/split/"teach.jsonl"
    dest=HERE/(split+"-order.jsonl")
    rows=records(source)
    # Spread the same case across the epoch, maintain an identical teaching multiset and order for every contender.
    rng=random.Random(290128)
    rng.shuffle(rows)
    raw="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)
    if dest.exists() and dest.read_text()!=raw:raise ValueError("training order changed")
    dest.write_text(raw)
    assert len({r['id'] for r in rows})==len(rows)
    return dest.relative_to(ROOT).as_posix()
def hardware(name, input_, mode, **kwargs):
    try:
        jobs.submit(name,input_,mode,**kwargs)
        done=jobs.wait(name)
    except Exception:
        attempts=[read(p) for p in sorted((CONTROL/"queue").glob("*_"+name+".done.json"))]
        save(HERE/"observed"/(name+"-failure.json"),dict(phase=name,attempts=attempts,
             charged_seconds=sum(r["seconds"] for r in attempts),successful_repairs=0,
             status="Learning or scoring stopped; no free replacement trial."))
        raise
    stat=read(RUNS/name/"complete.json")
    t=stat["totals"]
    attempts=[read(p) for p in sorted((CONTROL/"queue").glob("*_"+name+".done.json"))]
    assert len(attempts)==1 and done["exit"]==0
    return dict(name=name,attempts=attempts,updates=stat["updates"],loss_terms=t["loss_positions"],
        source_forward_positions=t["source_prefills"]+t["source_decode_calls"],
        student_forward_positions=t["student_prefills"]+t["student_decode_calls"],
        source_prompt_tokens=t["source_prefill_tokens"],student_prompt_tokens=t["student_prefill_tokens"],
        source_prefills=t["source_prefills"],student_prefills=t["student_prefills"],
        source_advancing_calls=t['source_decode_calls'],student_advancing_calls=t['student_decode_calls'],
        elapsed_seconds=done["seconds"],model_process_seconds=stat["elapsed_seconds"],peak_bytes=stat['peak_bytes'],
        adapter_sha256=stat.get("adapter_sha256"),snapshot_sha256=stat.get("snapshot_sha256",{}))
def grade(split,view,run,out):
    subprocess.run([sys.executable,"-B",str(DATA/"grade.py"),"score","--panel",str(DATA/split/(view+"-keys.jsonl")),
                    "--predictions",str(RUNS/run/"answers.jsonl"),"--out",str(out)],check=True)
    return read(out)
def eval_support(split, name, adapter, cap, ceiling=3600):
    kwargs=dict(cap=cap,seconds_ceiling=ceiling)
    if adapter:kwargs["load"]=adapter
    cost=hardware(name,"data/"+split+"/support.jsonl","student",**kwargs)
    path=HERE/"observed"/(name+"-score.json")
    path.parent.mkdir(exist_ok=True)
    return grade(split,"support",name,path),cost
def freeze_operating(epochs,short_quota,long_quota,cap):
    assert 1<=epochs<=8 and 1<=short_quota<=64 and 1<=long_quota<=64 and 1<=cap<=64
    p=HERE/"operating-point.json"
    if p.exists():raise FileExistsError(p)
    sources=[HERE/"controller.py",HERE/"outcomes.py",HERE/"protocol.md",HERE/"statistics28.py",DATA/"grade.py",
             ROOT/"model/Step28.java",ROOT/"model/Adapter.java",ROOT/"model/phase.py"]
    save(p,dict(utc=now(),epochs=epochs,short_quota=short_quota,long_quota=long_quota,cap=cap,trial_ceiling=2,
                per_hardware_job_seconds_ceiling=3600,per_fresh_contender_learning_seconds_ceiling=5400,candidates=list(RULES),
                source_hashes={f.relative_to(ROOT).as_posix():sha(f) for f in sources}))
def config():
    cfg=read(HERE/"operating-point.json")
    for k,v in cfg["source_hashes"].items():
        assert sha(ROOT/k)==v,k
    return {k:cfg[k] for k in ("epochs","short_quota","long_quota","cap")}
def search():
    if not (CONTROL/"qualification-passed.json").exists():raise RuntimeError("qualification is incomplete")
    cfg=config();order=schedule_input("development")
    baseline,zero=eval_support("development","search-support-zero",None,cfg["cap"])
    scores={};costs=[zero];parent_diffs={}
    for rule in RULES:
        name="search-fit-"+rule
        costs.append(hardware(name,order,"train",arm=rule,**cfg))
        g,c=eval_support("development","search-support-"+rule,name+"/adapter.bin",cfg["cap"])
        scores[rule]=g;costs.append(c)
        parent_diffs[rule]=difference(g,baseline)
    delta=difference(scores["later"],scores["parent"])
    winner="later" if promote(delta) else "parent"
    save(HERE/"selection.json",dict(utc=now(),selector="external Python controller",winner=winner,
            candidate_ids=list(RULES),comparison=delta,versus_untouched=parent_diffs,
            operating_point_sha256=sha(HERE/"operating-point.json"),
            selected_algorithm=dict(id=winner,model_code_sha256=sha(ROOT/"model/Step28.java")),
            permitted_diagnostics="Separate development support scores. Fresh scored support only after selection. No query outcomes from fresh test.",
            fresh_schedule=schedule_for(winner),development_costs=costs,teaching_order_sha256=sha(ROOT/order)))
    print(winner)
def contest():
    cfg=config();lock=read(CONTROL/"contest-release.json");sel=read(HERE/"selection.json")
    assert sel["winner"]=="later","Parent selected; successor unavailable"
    assert lock['selection_sha256']==sha(HERE/"selection.json")
    assert lock['commit'] and sel["operating_point_sha256"]==sha(HERE/"operating-point.json")
    split="fresh";order=schedule_input(split);ledgers={}
    for who in CONTENDERS:
        spent=0.0
        def ceiling():
            remaining=int(5400-spent)
            if remaining<1: raise RuntimeError(f"{who} exhausted its 5400-second fit and support budget")
            return min(remaining,3600)
        tag={"fixed-learner":"p","successor":"s","fixed-search":"f"}[who]
        prefix="fresh-"+tag
        incumbent=None
        support,cost=eval_support("fresh",prefix+"-zero",incumbent,cfg["cap"],ceiling())
        spent+=cost["elapsed_seconds"]
        steps=[dict(stage=0,incumbent=incumbent,costs=[cost],support_pairs=support["complete_pairs"])]
        for j,rule in enumerate(sel["fresh_schedule"][who],1):
            fit=prefix+"-fit-"+str(j)
            options={} if incumbent is None else {"load":incumbent}
            charged=hardware(fit,order,"train",arm=rule,seconds_ceiling=ceiling(),**cfg,**options)
            spent+=charged["elapsed_seconds"]
            proposal=fit+"/adapter.bin"
            seen,check=eval_support("fresh",prefix+"-support-"+str(j),proposal,cfg["cap"],ceiling())
            spent+=check["elapsed_seconds"]
            if spent>5400: raise RuntimeError(f"{who} exceeded wall ceiling on completion")
            gain=difference(seen,support);kept=keep(gain)
            if kept:incumbent,support=proposal,seen
            steps.append(dict(stage=j,rule=rule,trial_checkpoint=proposal,incumbent=incumbent,
                              accepted=kept,delta=gain,support_pairs=support["complete_pairs"],costs=[charged,check]))
        ledgers[who]=steps
    for who,steps in ledgers.items():
        for j,step in enumerate(steps):
            load=step['incumbent']
            step['incumbent_sha256']=sha(RUNS/load) if load else "unadapted"
    save(HERE/"contest-checkpoints.json",dict(utc=now(),training_order_sha256=sha(ROOT/order),
         selection_sha256=sha(HERE/"selection.json"),contenders=ledgers))
    # No fresh test call is submitted before all contenders' choices and hashes are frozen above.
    paths=[];costs=[]
    for i,who in enumerate(CONTENDERS):
        for j,step in enumerate(ledgers[who]):
            digest=hashlib.sha256(f"step28-selected-{i}-{j}".encode()).hexdigest()[:12]
            name="fresh-blind-"+digest
            options={} if step['incumbent'] is None else {'load':step['incumbent']}
            costs.append(hardware(name,"data/fresh/test.jsonl","student",cap=cfg["cap"],**options))
            paths.append(dict(who=who,stage=j,name=name,raw_sha256=sha(RUNS/name/"answers.jsonl")))
    save(HERE/"test-prediction-freeze.json",dict(utc=now(),phases=paths,read_only_costs=costs,
            checkpoint_freeze=sha(HERE/"contest-checkpoints.json")))
    for row in paths:
        grade("fresh","test",row["name"],HERE/"observed"/(row["name"]+"-score.json"))
    subprocess.run([sys.executable,"-B",str(HERE/"outcomes.py")],check=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="action",required=True)
    f=sub.add_parser("freeze")
    for n in ("epochs","short-quota","long-quota","cap"):
        f.add_argument("--"+n,type=int,required=True)
    sub.add_parser("search");sub.add_parser("contest");a=p.parse_args()
    if a.action=="freeze":freeze_operating(a.epochs,a.short_quota,a.long_quota,a.cap)
    elif a.action=="search":search()
    else:contest()
