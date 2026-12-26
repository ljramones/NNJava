"""Independent read-only checks of completed Step 29 grouping arms and cold generations."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct

ARMS = tuple(f"{schedule}-{order}" for schedule in ("alternating", "joint") for order in ("AB", "BA"))


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def by(items, key):
    d = defaultdict(list)
    for r in items:
        d[key(r)].append(r)
    return d


def check_input(directory):
    command = read(directory / "command.json")
    path = Path(command["input"])
    # Inputs are frozen separately and may move with a review copy.
    if path.exists():
        assert sha(path) == command["input_sha256"]
    assert sha(directory / "jobs.tsv") == command["jobs_sha256"]
    return command


def fit(directory, verify_weights):
    meta = read(directory / "complete.json")
    fixed = meta["mode"] == "fixed"
    assert check_input(directory)["phase"] == "train" and meta["exit"] == 0
    states = rows(directory / "states.jsonl")
    assert [r["index"] for r in states] == list(range(len(states)))
    keyed = {(s["side"], tuple(s["prefix"])): s for s in states}
    assert len(keyed) == len(states)
    gold = []
    for side in range(2):
        seq = []
        while len(seq) < 128:
            r = keyed[(side, tuple(seq))]
            seq.append(r["source_top"])
            if r["eog"]:
                break
        assert r["eog"]
        gold.append(seq)
    lengths = [len(s) for s in gold]
    cap = read(directory / "capture.json")
    assert lengths == cap["lengths"]
    assert cap["work"]["student_prefills"] == cap["work"]["teacher_prefills"] == 2
    assert cap["work"]["student_decode_calls"] == cap["work"]["teacher_decode_calls"] == sum(lengths) - 2
    work = meta["native_work"]
    if fixed:
        assert len(states) == sum(lengths) and work == cap["work"]
    else:
        assert work["rollout_cache_misses"] + work["rollout_cache_hits"] == 4608
        assert len(states) == sum(lengths) + work["rollout_cache_misses"]
    assert len(meta["snapshots"]) == 12
    initial = {v for k, v in meta["snapshots"].items() if k.endswith("start.bin")}
    expected_initial = "2dd5cf1297966e9a92bc195042e59b6d98776250718dea61476e8f8290f20778"
    assert initial == {expected_initial}, "Adapter initialization differs from the Step 28 reference"
    for name, checkpoint_sha in meta["snapshots"].items():
        path = directory / name
        step = {"start.bin": 0, "midpoint.bin": 48, "adapter.bin": 96}[path.name]
        if path.exists():
            with path.open("rb") as f:
                assert struct.unpack(">5I", f.read(20)) == (0x53323741, 4096, 128256, 8, step)
        if verify_weights:
            assert sha(path) == checkpoint_sha
    terms = by(rows(directory / "terms.jsonl"), lambda t: (t["arm"], t["step"]))
    updates = {(r["arm"], r["step"] - 1): r for r in rows(directory / "updates.jsonl")}
    assert set(terms) == set(updates) == {(a,s) for a in ARMS for s in range(96)}
    budget = {}
    reference = {}
    common = len(read(directory / "common-prefix.json")["ids"])
    for arm in ARMS:
        coverage = [Counter(), Counter()]
        for block in range(48):
            block_terms = terms[(arm, block * 2)] + terms[(arm, block * 2 + 1)]
            block_multiset = Counter()
            for side in range(2):
                relevant = [t for t in block_terms if t["side"] == side]
                assert sorted(t["block_slot"] for t in relevant) == list(range(12))
            for half in range(2):
                step = 2 * block + half
                group = terms[(arm, step)]
                assert len(group) == updates[(arm, step)]["loss_terms"] == 12
                assert updates[(arm, step)]["block"] == block
                assert math.isclose(math.fsum(t["kl"] for t in group), updates[(arm, step)]["kl_sum"], abs_tol=1e-10)
                if arm.startswith("joint"):
                    assert Counter(t["side"] for t in group) == {0: 6, 1: 6}
                else:
                    assert Counter(t["side"] for t in group) == {int(arm.endswith("BA")) ^ half: 12}
            histories = [[], []]
            for t in block_terms:
                s = states[t["state"]]
                side = t["side"]
                assert 0 <= t["student_top"] < 128256 and math.isfinite(t["kl"]) and s["side"] == side
                if fixed:
                    pos = (12 * block + t["block_slot"]) % lengths[side]
                    assert s["prefix"] == gold[side][:pos] and s["source_top"] == t["emitted"]
                else:
                    assert s["prefix"] == histories[side] and t["student_top"] == t["emitted"]
                    if t["eog"]:
                        histories[side] = []
                    else:
                        histories[side].append(t["emitted"])
                good_prefix = s["prefix"] == gold[side][:len(s["prefix"])] and len(s["prefix"]) < lengths[side]
                ct = coverage[side]
                ct["total"] += 1
                ct["on_teacher_prefix"] += good_prefix
                ct["teacher_object_fork_prefix"] += good_prefix and len(s["prefix"]) == common
                ct["teacher_termination_prefix"] += good_prefix and s["eog"]
                ct["emitted_eog"] += t["eog"]
                block_multiset[(side, t["state"])] += 1
            if fixed:
                if block not in reference:
                    reference[block] = block_multiset
                assert block_multiset == reference[block]
        assert [c["total"] for c in coverage] == [576,576]
        elapsed = sum(updates[(arm, step)]["elapsed_ns"] for step in range(96))
        budget[arm] = dict(optimizer_steps=96, update_elapsed_seconds=elapsed / 1e9,
                           loss_positions=[dict(c) for c in coverage])
    return dict(mode=meta["mode"], initial_sha256=initial.pop(), teacher_trajectory_lengths=lengths,
                common_teacher_prefix_tokens=common, budget=budget, native_work=work,
                elapsed_seconds=meta["elapsed_seconds"], peak_bytes=meta["peak_bytes"])


def cold(directory):
    command = check_input(directory)
    assert command["phase"] == "eval"
    meta = read(directory / "complete.json")
    fits = directory.parent / directory.name.removesuffix("-cold")
    fit_meta = read(fits / "complete.json")
    assert meta["train_checkpoint_hashes"] == fit_meta["snapshots"] and meta["pid"] != fit_meta["pid"]
    jobs = [line.split("\t") for line in (directory / "jobs.tsv").read_text().splitlines()]
    assert all(r[3] == "" for r in jobs)
    assignment = {r[0] for r in jobs if r[1] != "retention"}
    key = lambda r: (r["id"],r["schedule"],r["order"],r["step"])
    answers = {key(r): r for r in rows(directory / "answers.jsonl")}
    positions = by(rows(directory / "positions.jsonl"), key)
    assert set(answers) == set(positions)
    arms = [("start","common",0)] + [(a.split("-")[0], a.split("-")[1], step) for a in ARMS for step in (48, 96)]
    assert set(answers) == {(r[0], *arm) for r in jobs for arm in arms}
    base = {}
    matched = 0
    cap = 0
    for k, group in positions.items():
        answer = answers[k]
        ids = [r["token"] for r in group]
        assert [r["pos"] for r in group] == list(range(len(group)))
        assert ids == answer["emitted_ids"] and not any(r["eog"] for r in group[:-1])
        assert len(group) <= 32 and (group[-1]["eog"] or len(group) == 32)
        assert (answer["stop"] == "eog") == group[-1]["eog"]
        cap += not group[-1]["eog"]
        for i, r in enumerate(group):
            p = (k[0], tuple(ids[:i]))
            if p in base:
                assert base[p] == r["base_sha256"]
                matched += 1
            else:
                base[p] = r["base_sha256"]
            if k[-1] == 0:
                assert r["base_sha256"] == r["student_sha256"]
        if k[-1] == 0 and k[0] in assignment:
            feature = directory / "features" / (k[0] + ".f32")
            assert feature.stat().st_size == 16384 and sha(feature) == answer["first_hidden_sha256"]
    native = meta["native_work"]
    assert native["teacher_prefills"] == native["teacher_decode_calls"] == 0
    assert len(answers) == native["student_prefills"] and sum(map(len, positions.values())) - len(answers) == native["student_decode_calls"]
    forced = rows(directory / "forced-features.jsonl")
    common = read(fits / "common-prefix.json")["ids"]
    train_jobs = {r.split("\t")[0]: r.split("\t")[2] for r in (fits / "jobs.tsv").read_text().splitlines()}
    eval_jobs = {r[0]: r[2] for r in jobs}
    shared_ids = set(train_jobs) & set(eval_jobs)
    assert len(shared_ids) == 2 and all(train_jobs[k] == eval_jobs[k] for k in shared_ids)
    training_states = {(r["id"], tuple(r["prefix"])): r for r in rows(fits / "states.jsonl")}
    cross_process = 0
    for prefix, base_hash in base.items():
        if prefix in training_states:
            assert training_states[prefix]["base_sha256"] == base_hash
            cross_process += 1
    for r in forced:
        file = directory / "forced-features" / (r["id"] + ".f32")
        assert file.stat().st_size == 16384 and sha(file) == r["hidden_sha256"]
        assert r["prefix"] == common
        if r["id"] in shared_ids:
            original = training_states[(r["id"], tuple(common))]
            assert original["base_sha256"] == r["base_sha256"] and original["hidden_sha256"] == r["hidden_sha256"]
    assert {r["id"] for r in forced} == assignment
    return dict(answers=len(answers), terminated=len(answers) - cap, hit_cap=cap, native_work=native,
                shared_prefix_base_hashes_rechecked=matched, unique_prompt_prefixes=len(base),
                cross_process_base_hashes_rechecked=cross_process, cross_process_common_prefix_features_rechecked=len(shared_ids),
                source_free_capture_rows=len(forced), training_pid=fit_meta["pid"], cold_pid=meta["pid"],
                elapsed_seconds=meta["elapsed_seconds"], peak_bytes=meta["peak_bytes"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--verify-weights", action="store_true", help="Hash every local weight file")
    args = ap.parse_args()
    results = {}
    for p in sorted(args.runs.glob("*/complete.json")):
        if (p.parent / "terms.jsonl").exists():
            results[p.parent.name] = fit(p.parent, args.verify_weights)
        elif (p.parent / "answers.jsonl").exists() and (p.parent / "forced-features.jsonl").exists():
            results[p.parent.name] = cold(p.parent)
    starts = {rec["initial_sha256"] for rec in results.values() if "initial_sha256" in rec}
    assert len(starts) <= 1
    output = json.dumps(results, indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end="")
