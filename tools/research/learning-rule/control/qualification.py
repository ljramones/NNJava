"""Run the prespecified development diagnostic and qualifying fits, using one GPU worker."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
from jobs import ROOT,C,submit,wait,read,save,now

R=ROOT/"runs";D=ROOT/"data"
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def main():
    for name in ("qual-parent","qual-source"):wait(name)
    selected=D/"selected"
    # The independent data steward computes this after both native exits, with the frozen selector.
    if not (selected/"selection.json").is_file():
        subprocess.run([sys.executable,"-B",str(D/"select.py"),"--parent",str(R/"qual-parent/answers.jsonl"),"--source",str(R/"qual-source/answers.jsonl"),"--out",str(selected)],check=True)
    selection=read(selected/"selection.json")
    lengths={x["id"]:len(x["emitted_ids"]) for x in rows(R/"qual-source/answers.jsonl")}
    teacher_rows={x["id"]:x for x in rows(R/"qual-source/answers.jsonl")}
    spec=read(C/"qualification-design.json")
    fits=[];evals=[];chosen={}
    for task in ("short","two"):
        eligible=selection[task]["chosen"]
        if eligible is None:continue
        recs=rows(selected/task/"teach.jsonl")
        key=eligible["target"]
        assert all(teacher_rows[x["id"]]["stop"]=="eog" for x in recs)
        length=max(lengths[r["id"]] for r in recs)
        quota=max(8,length+2) if task=="short" else max(12,length+3)
        chosen[task]=dict(target=key,full_target_length=lengths[key],ordinary_quota=quota)
        if task=="short":
            for phase,alg in [("diag-coverage","diag-full"),("diag-early","diag-early")]:
                fits.append(dict(name=phase,input="data/selected/short/target.jsonl",mode="train",arm=alg,short_quota=lengths[key],epochs=spec["diagnostic_epochs"]))
        fits.append(dict(name="fix-"+task,input=f"data/selected/{task}/teach.jsonl",mode="train",arm="parent",short_quota=quota,long_quota=quota,epochs=spec["qualification_epochs"]))
        for phase,source in [("qual-test-"+task,None),("cold-"+task,"fix-"+task)]+([("cold-coverage","diag-coverage"),("cold-early","diag-early")] if task=="short" else []):
            j=dict(name=phase,input=f"data/selected/{task}/eval.jsonl",mode="student")
            if source:j.update(load=source+"/adapter.bin")
            evals.append(j)
    save(C/"qualification-schedule.json",dict(utc=now(),chosen=chosen,fits=fits,evaluation=evals))
    for job in fits:
        submit(**job)
    for job in fits:
        wait(job["name"])
    for job in evals:submit(**job)
    for job in evals:wait(job["name"])
    save(C/"qualification-hardware-done.json",dict(utc=now(),phases=len(fits)+len(evals)+2))
if __name__=="__main__":main()
