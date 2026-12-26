"""Prepare a development-only Step 26 parity slice without evaluation keys."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = Path("/private/tmp/nnjava-step26")
def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def write(path, data):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data))
def main():
    dev = rows(ORIGINAL / "data/evaluator/dev.jsonl")
    task = {"orchard":"direct", "studio":"two_hop", "ferry":"two_hop", "weaving":"direct"}
    subset = [r for r in dev if r["pair"].endswith("-1") and r["task"] == task[r["family"]]]
    assert len(subset) == 8
    jobs = [dict(id=r["id"], case_id=r["case_id"], question=r["question"], source=r["document"], format="bridge") for r in subset]
    write(HERE / "bridge.jsonl", jobs)
    selected = {row["id"] for row in jobs}
    old = rows(ORIGINAL / "model/results/dev/positions.jsonl")
    expected = []
    for row in old:
        if row["id"] not in selected or row["arm"] not in ("student_only", "source"):
            continue
        side = "student" if row["arm"] == "student_only" else "source"
        expected.append(dict(id=row["id"], side=side, pos=row["pos"], token=row["token"], sha=row[side + "_logits_sha256"]))
    write(HERE.parent / "audit/bridge-reference.jsonl", expected)
if __name__ == "__main__":
    main()
