"""Export text under neutral identities only after all four frozen models complete."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
def main():
    target = ROOT / "blind/predictions"
    target.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for arm in ("cold-a","cold-b","cold-c","cold-d"):
        src = ROOT / "runs" / arm
        assert (src / "complete.json").is_file()
        rows=[json.loads(v) for v in (src/"answers.jsonl").read_text().splitlines()]
        out=[{k:r[k] for k in ("id","generated","stop")} for r in rows]
        assert len({r["id"] for r in out})==len(out)==416
        dst = target/(arm+".jsonl")
        dst.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in out))
        provenance[arm]=hashlib.sha256(dst.read_bytes()).hexdigest()
    (target.parent/"prediction-hashes.json").write_text(json.dumps(provenance,indent=2)+"\n")
if __name__=="__main__":
    main()
