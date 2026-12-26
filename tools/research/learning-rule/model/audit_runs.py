"""Verify hardware ledgers and reconstruct the equal-work contrast from token records.

A completed packet can be audited without the checkpoint or Java. When optional adapter
binaries are present their digests and checkpoint update counts are also checked.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import struct


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def allocations(arm, sequence, stopping_tokens):
    n = len(sequence)
    if arm == "diag-early":
        stop = (n + 1) // 2
        q, rem = divmod(n, stop)
        return [q + int(i < rem) if i < stop else 0 for i in range(n)]
    weights = [1] * n
    if arm == "later":
        transferred = 0
        for i, p in enumerate(sequence):
            if transferred >= n // 4:
                break
            if p["student_top"] == p["source_top"] or p["token"] in stopping_tokens or p["source_top"] in stopping_tokens:
                continue
            donors = [j for j in range(i)
                      if sequence[j]["rollout"] == p["rollout"] and weights[j] == 1
                      and sequence[j]["student_top"] == sequence[j]["source_top"]
                      and sequence[j]["token"] not in stopping_tokens]
            if donors:
                weights[donors[0]] -= 1
                weights[i] += 1
                transferred += 1
    return weights


def audit(root):
    completed = sorted(p.parent for p in root.rglob("complete.json") if (p.parent/"positions.jsonl").is_file())
    summaries, diagnostics = {}, collections.defaultdict(list)
    stop = {128001,128008,128009}
    shared_base, shared_source = {}, {}
    for directory in completed:
        key = str(directory.relative_to(root))
        opts = read(directory/"command.json")["options"]
        complete = read(directory/"complete.json")
        assert complete["exit"] == 0
        sequence = rows(directory/"positions.jsonl")
        answers = rows(directory/"answers.jsonl")
        mode = opts["mode"]
        arm = opts["arm"] if mode == "train" else mode
        train = mode == "train"
        grouped = collections.defaultdict(list)
        for row in sequence:
            grouped[row["id"], row["epoch"]].append(row)
        prompts = {}
        for line in (directory/"jobs.tsv").read_text().splitlines():
            i,fmt,s,t,q=line.split("\t")
            assert i not in prompts
            assert bool(s) == (mode != "source") and bool(t) == (mode != "student")
            prompts[i] = (s,t)
        shared_count = 0
        for index, a in enumerate(answers):
            arr = grouped[a["id"],a["epoch"]]
            expected = allocations(arm,arr,stop) if train else [0]*len(arr)
            assert [p["loss_weight"] for p in arr]==expected
            assert a["loss_positions"] == sum(expected)
            assert a["positions"] == len(arr)
            assert a["source_prefills"]+a["source_decode_calls"] == (0 if mode=="student" else len(arr))
            assert a["student_prefills"]+a["student_decode_calls"] == (0 if mode=="source" else len(arr))
            assert a["teacher_selections"] == sum(p["teacher"] for p in arr)
            if train:
                assert a["update_before"] == index and a["update_after"] == index+1
                assert abs(a["kl_sum"] - sum(p["kl"]*w for p,w in zip(arr,expected))) < 1e-8
            prev = None
            prefix = []
            job = prompts[a["id"]]
            for p in arr:
                assert 0 <= p["token"] < 128256 and p["eog"]==(p["token"] in stop)
                assert p["teacher"] == (arm in ("diag-early","diag-full","source"))
                assert p["token"] == p["source_top" if p["teacher"] else "student_top"]
                if p["rollout"] != prev:
                    prefix=[]; prev=p["rollout"]
                assert p["pos"] == len(prefix)
                for prompt, sha_key, table in [(job[0],"base_logits_sha256",shared_base),(job[1],"source_logits_sha256",shared_source)]:
                    if not prompt:
                        assert p[sha_key] is None
                        continue
                    k = (prompt,tuple(prefix))
                    if k in table:
                        shared_count+=1
                        assert p[sha_key] == table[k], (directory,sha_key,a["id"],p["pos"])
                    table[k]=p[sha_key]
                prefix.append(p["token"])
        if train:
            for name,updates in [("start.bin",0),("midpoint.bin",len(answers)//2),("adapter.bin",len(answers))]:
                path = directory/name
                if path.exists():
                    with path.open("rb") as stream:
                        header=struct.unpack(">5I",stream.read(20))
                    assert header==(0x53323741,4096,128256,8,updates)
                    assert complete["snapshot_sha256"][name]==sha(path)
        summary = dict(rows=len(answers), positions=len(sequence),
                       loss=sum(r["loss_positions"] for r in answers), shared_base_or_source_hashes=shared_count,
                       direct_teacher_tokens=sum(r["teacher_selections"] for r in answers))
        summaries[key]=summary
        if arm in ("diag-full","diag-early"):
            digest = read(directory/"command.json")["jobs_sha256"]
            path = [(a["id"],a["epoch"],a["rollout"],a["pos"],a["token"],a["base_logits_sha256"],a["source_logits_sha256"]) for a in sequence]
            work = {k:complete["totals"][k] for k in ["positions","loss_positions","student_prefills","source_prefills","student_prefill_tokens","source_prefill_tokens","student_decode_calls","source_decode_calls"]}
            diagnostics[digest].append((arm,key,complete["snapshot_sha256"]["start.bin"],path,work))
    comparisons=[]
    for fingerprint,arms in diagnostics.items():
        aa=[r for r in arms if r[0]=="diag-early"];bb=[r for r in arms if r[0]=="diag-full"]
        for a in aa:
            for b in bb:
                assert a[2:]==b[2:], (a[1],b[1])
                comparisons.append(dict(early=a[1],full=b[1],same_gguf_prefixes_and_draws=len(a[3]),same_work=a[4],initial_adapter=a[2],jobs=fingerprint))
    return dict(checked_phases=summaries,checked_rows=sum(r["rows"] for r in summaries.values()),checked_positions=sum(r["positions"] for r in summaries.values()),
                exact_diagnostic_comparisons=comparisons,shared_frozen_distributions=sum(r["shared_base_or_source_hashes"] for r in summaries.values()))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--runs",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    stats=audit(args.runs)
    args.out.write_text(json.dumps(stats,indent=2)+"\n")
    print(f"Checked {len(stats['checked_phases'])} phases and {stats['checked_positions']} positions.")
