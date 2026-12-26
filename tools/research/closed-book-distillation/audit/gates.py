"""Independent checks at the three phase boundaries. Read only development and fit data."""
import collections
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
C,R = ROOT/"control", ROOT/"runs"
def read(path):
    return json.loads(path.read_text())
def lines(path):
    return [json.loads(t) for t in path.read_text().splitlines() if t]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name, obj):
    (C/name).write_text(json.dumps(obj,indent=2)+"\n")
    return obj
def bridge():
    ref=lines(ROOT/"audit/bridge-reference.jsonl")
    actual={}
    for arm in ("source","student"):
        for row in lines(R/("bridge-"+arm)/"positions.jsonl"):
            actual[arm,row["id"],row["pos"]]=(row["token"],row[arm+"_logits_sha256"])
    mismatches=[row for row in ref if actual.get((row["side"],row["id"],row["pos"]))!=(row["token"],row["sha"])]
    result=save("bridge-gate.json",dict(passed=not mismatches and len(actual)==len(ref),reference_positions=len(ref),observed_positions=len(actual),mismatches=mismatches))
    assert result["passed"]
def development():
    model=R/"dev-train"
    answers=[lines(p)[0] for p in (model/"inprocess-answers.jsonl",R/"dev-reload/answers.jsonl")]
    positions=[lines(p) for p in (model/"inprocess-positions.jsonl",R/"dev-reload/positions.jsonl")]
    frame=lambda rows:[(x["pos"],x["token"],x["student_logits_sha256"]) for x in rows]
    canary=lines(C/"chosen-development.jsonl")[0]["id"]
    sources={i["id"]:i["generated"] for i in lines(R/"dev-source/answers.jsonl")}
    parent={i["id"]:i["generated"] for i in lines(R/"dev-parent/answers.jsonl")}
    label={row["id"]:row["answer"] for row in lines(ROOT/"data/dev/canary-keys.jsonl")}[canary]
    sys.path.insert(0,str(ROOT/"data/dev"))
    from check import field
    choices=[r["answer"] for r in lines(ROOT/"data/dev/canary-keys.jsonl")]
    def correct(text):
        return field(text,{"choices":choices})["value"]==label
    checksum=sha(model/"adapter.bin")
    checks=dict(same_record=all(x["id"]==canary for x in answers), source_correct=correct(sources[canary]), parent_initially_incorrect=not correct(parent[canary]), post_training_correct=correct(answers[0]["generated"]), cold_correct=correct(answers[1]["generated"]), reload_full_logits_match=frame(positions[0])==frame(positions[1]), separate_process=read(model/"model.json")["pid"]!=read(R/"dev-reload/model.json")["pid"], same_adapter=read(R/"dev-reload/command.json")["input_adapter_sha256"]==checksum)
    source_gate=read(ROOT/"data/dev/observed-gate.json")
    source_ok=source_gate["source_readiness"]["gate_met"]
    assert isinstance(source_ok,bool)
    result={"pass":all(checks.values()) and source_ok and read(C/"bridge-gate.json")["passed"],"source_gate_pass":source_ok,"checks":checks,"canary":canary,"expected":label,"source":sources[canary],"parent":parent[canary],"post_training":answers[0]["generated"],"cold":answers[1]["generated"],"full_logit_vectors_equal":len(positions[1]) if checks["reload_full_logits_match"] else 0,"adapter_sha256":checksum,"updates":read(model/"complete.json")["updates"]}
    print(save("development-gate.json",result))
def training():
    arms=("ordinary","first","adaptive")
    cfg=read(C/"method.json")
    schedule=lines(C/"teaching-order.jsonl")*cfg["epochs"]
    shared=set()
    budgets={}
    hashes={}
    for arm in arms:
        d=R/("train-"+arm)
        m=read(d/"model.json")
        shared.add((m["initial_a_sha256"],m["initial_b_sha256"]))
        a=lines(d/"answers.jsonl")
        assert [r["id"] for r in a]==[r["id"] for r in schedule]
        chunks=collections.defaultdict(list)
        for row in lines(d/"positions.jsonl"):
            chunks[row["update_before"]].append(row)
        for index,(expected,row) in enumerate(zip(schedule,a)):
            positions=chunks[index]
            n=cfg["short_quota"] if expected["format"]=="short" else cfg["long_quota"]
            assert row["loss_positions"]==len(positions)==n and row["update_after"]==index+1
            assert row["source_prefills"]+row["source_decode_calls"]==row["student_prefills"]+row["student_decode_calls"]==n
            for p in positions:
                truth=arm=="first" and p["pos"]==0 or arm=="adaptive" and p["jsd"]>=cfg["threshold_nats"]
                assert p["kl"]>=0 and p["teacher"]==truth and p["token"]==p["source_top" if truth else "student_top"]
        budgets[arm]=read(d/"complete.json")["totals"]
        hashes[arm]=sha(d/"adapter.bin")
    assert len(shared)==1 and len(set(hashes.values()))==3
    (ROOT / "audit/training-budgets.json").write_text(json.dumps(dict(equal_budgets=True,cheaper_cost_demonstrated=False,updates=len(schedule),loss_positions_per_arm=budgets[arms[0]]["loss_positions"]),indent=2)+"\n")
    print(save("training-gate.json",{"pass": True,"matched_updates":len(schedule),"identical_initialization":list(shared)[0],"arms":budgets,"adapter_sha256":hashes}))
if __name__=="__main__":
    {"bridge":bridge,"development":development,"training":training}[sys.argv[1]]()
