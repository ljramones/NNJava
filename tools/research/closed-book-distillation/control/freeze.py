"""Freeze the policies, tools and pretraining inputs before the first reserved update."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import random

R = Path(__file__).resolve().parents[1]
C = R / "control"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, obj):
    p.write_text(json.dumps(obj, indent=2) + "\n")
def main():
    if (C / "freeze.json").exists():
        raise FileExistsError("Training plan already frozen")
    paths = json.loads((C / "paths.json").read_text())
    rows = [json.loads(s) for s in (R / "data/train/teaching.jsonl").read_text().splitlines()]
    assert len(rows)==192 and len({r["case_id"] for r in rows})==64
    random.Random(27331).shuffle(rows)
    (R / paths["train"]).write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows))
    arm_map = ["parent","first","ordinary","adaptive"]
    random.Random(9582301).shuffle(arm_map)
    save(C / "unblinding.json",dict(zip(("cold-a","cold-b","cold-c","cold-d"),arm_map)))
    order = ["train-ordinary","train-first","train-adaptive"]
    random.Random(582037).shuffle(order)
    files = [p for d in ("model","score","data","control") for p in (R / d).rglob("*") if p.is_file() and p.suffix in {".py",".java",".md",".json",".jsonl"} and "__pycache__" not in p.parts and "queue" not in p.parts and p.name not in {"lock.json","release.json","training-gate.json"}]
    save(C / "freeze.json",{"utc":datetime.now(timezone.utc).isoformat(),"arm_order":order,"training_schedule":"One seeded, mixed permutation of 192 examples; same permutation in both epochs and all arms. No early stopping; score final update.","sha256":{str(p.relative_to(R)):sha(p) for p in sorted(files)}})
if __name__=="__main__":
    main()
