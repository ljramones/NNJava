"""Check the supplementary forced-margin attribution against the original Java adapter."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--components", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    java = Path(read(HERE / "pinned-runtime.json")["java"])
    jobs = []
    for run, data in read(args.components)["runs"].items():
        fit = args.runs / run
        cold = args.runs / (run + "-cold")
        train = rows(Path(read(fit / "command.json")["input"]))
        # Recover the mapping from model inputs; the scorer key is unnecessary.
        prompts = {}
        for row in rows(Path(read(cold / "command.json")["input"])):
            if row["format"] == "retention":
                continue
            side = [x["case_id"] for x in train].index(row["case_id"])
            view = "teaching" if train[side]["question"] == row["question"] else "heldout"
            prompts[side,view] = row["id"]
        tokens = [str(x["token"]) for x in data["fork"]]
        for row in data["values"]:
            arm = "alternating-AB" if row["step"] == 0 else row["arm"]
            name = {0:"start.bin", 48:"midpoint.bin", 96:"adapter.bin"}[row["step"]]
            for side, label in enumerate("AB"):
                hidden = cold / "forced-features" / (prompts[side,row["wording"]] + ".f32")
                jobs.append([str(fit / arm / name), str(hidden), *tokens, repr(row["margin_add_on_id_" + label])])
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        jobfile = tmp / "jobs.tsv"
        jobfile.write_text("".join("\t".join(job) + "\n" for job in jobs))
        subprocess.run([str(java.with_name("javac")), "-d", str(tmp), str(HERE/"Adapter.java"), str(HERE/"CheckMarginRows.java")], check=True)
        proc = subprocess.run([str(java), "-Xmx500m", "-cp", str(tmp), "CheckMarginRows", str(jobfile)],
                              check=True, text=True, capture_output=True)
    args.out.write_text(json.dumps(dict(checked=len(jobs), exit=proc.returncode,
                         method="Unchanged Step 28 Adapter.apply on the serialized checkpoint and forced-prefix hidden state",
                         stdout=proc.stdout.strip()), indent=2) + "\n")
    print(proc.stdout.strip())
