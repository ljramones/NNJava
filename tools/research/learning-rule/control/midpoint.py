"""Read-only midpoint measurements on qualification. Never use these to select an adapter."""
from jobs import ROOT,C,read,save,submit,wait,now
import time
def main():
    plan=read(C/"qualification-schedule.json")
    cases=[]
    for fit in plan["fits"]:
        phase=fit["name"]
        task="two" if phase=="fix-two" else "short"
        cases.append(dict(name="mid-"+phase,input=f"data/selected/{task}/eval.jsonl",mode="student",load=phase+"/midpoint.bin"))
    save(C/"midpoint-plan.json",dict(utc=now(),purpose="Descriptive qualification learning curve, blinded factual scoring after checkpoint freeze. Final controls alone determine the qualification decision.",jobs=cases))
    while not (C/"qualification-hardware-done.json").is_file():
        time.sleep(.6)
    for j in cases:submit(**j)
    for j in cases:wait(j["name"])
    save(C/"midpoints-done.json",dict(utc=now()))
if __name__=="__main__":main()
