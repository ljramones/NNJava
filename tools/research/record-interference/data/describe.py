"""Descriptive checks on Step 29 source teachers, free answers and scored outcomes."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

from grade import extract
from score import DATA, RUNS, rows, save, lines


def teacher_path(states):
    by_prefix = {tuple(s["prefix"]): s for s in states}
    assert len(by_prefix) == len(states)
    path = []
    prefix = ()
    while True:
        state = by_prefix[prefix]
        path.append(state)
        if state["eog"]:
            return path
        assert len(path) <= 128
        prefix += (state["source_top"],)


def source_answers(pair, mode):
    states = rows(RUNS / f"{pair}-{mode}" / "states.jsonl")
    keys = {r["id"]: r for r in rows(DATA / pair / "eval-keys.jsonl")}
    report = {}
    for side in (0, 1):
        path = teacher_path([r for r in states if r["side"] == side])
        student_id = path[0]["id"]
        assert all(r["id"] == student_id for r in path)
        key = keys[student_id]
        generated = "".join(r["source_piece"] for r in path if not r["eog"])
        vocab = [dict(role=f["role"], choices=f["choices"]) for f in key["fields"]]
        asserted, _ = extract(generated, vocab)
        gold = [f["answer"] for f in key["fields"]]
        report[student_id] = dict(pair=pair, id=student_id, side=key["side"], generated=generated, expected=gold,
                asserted=asserted, field_correct=[a == b for a, b in zip(asserted, gold)],
                correct=asserted == gold, token_ids=[r["source_top"] for r in path],
                token_pieces=[r["source_piece"] for r in path])
    assert len(report) == 2
    return report


def first_difference(generated, expected):
    return next((i for i, (a, b) in enumerate(zip(generated, expected)) if a != b),
                min(len(generated), len(expected)) if len(generated) != len(expected) else None)


def compute(mode):
    out = DATA / "results" / mode
    all_items = rows(out / "items.jsonl")
    pair_names = sorted(set(r["pair"] for r in all_items))
    source = {}
    failures = []
    for p in pair_names:
        source[p] = source_answers(p, mode)
        by_id = source[p]
        cold = RUNS / f"{p}-{mode}-cold"
        answers = {(r["schedule"],r["order"],r["step"],r["id"]):r for r in rows(cold / "answers.jsonl")}
        by_pos = defaultdict(list)
        for r in rows(cold / "positions.jsonl"):
            by_pos[r["schedule"],r["order"],r["step"],r["id"]].append(r)
        for item in (r for r in all_items if r["pair"] == p and r["task"] == "two"):
            k=(item["schedule"],item["order"],item["step"],item["id"])
            a=answers[k]; positions=by_pos[k]
            assert a["emitted_ids"] == [q["token"] for q in positions]
            assert list(range(len(positions))) == [q["pos"] for q in positions]
            d=dict(pair=p,id=item["id"],schedule=item["schedule"],order=item["order"],step=item["step"],
                    view=item["view"],expected=item["expected"],asserted=item["asserted"],
                    generated=item["generated"],first_wrong_semantic_field=item["first_wrong_field"])
            if item["view"] == "teach":
                t=by_id[item["id"]]
                j=first_difference(a["emitted_ids"],t["token_ids"])
                d.update(source_teacher=t["generated"],source_greedy_first_difference_position0=j)
                if j is not None:
                    d.update(student_token_at_difference=a["emitted_ids"][j] if j<len(a["emitted_ids"]) else None,
                            student_piece_at_difference=positions[j]["piece"] if j<len(positions) else None,
                            source_token_at_difference=t["token_ids"][j] if j<len(t["token_ids"]) else None,
                            source_piece_at_difference=t["token_pieces"][j] if j<len(t["token_pieces"]) else None)
            failures.append(d)
    lines(out / "source-teachers.jsonl",(v for p in source.values() for v in p.values()))
    lines(out / "field-and-token-differences.jsonl",failures)
    by_key = {(r["pair"],r["schedule"],r["order"],r["step"],r["id"]): r for r in all_items}
    def delta(after,before):
        return "gained" if after and not before else "lost" if before and not after else "unchanged"
    with (out/"per-case-contrasts.csv").open("w", newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["document","family","case_id","side","view","task","order","adam_steps","gold","parent","alternating","joint",
                         "net_alternating_vs_parent","net_joint_vs_parent","net_joint_vs_alternating",
                         "worker_or_first_joint_vs_alternating","object_joint_vs_alternating","natural_end_alternating","natural_end_joint"])
        for r in (x for x in all_items if x["schedule"]=="joint"):
            p,o,n,i=r["pair"],r["order"],r["step"],r["id"]
            parent=by_key[p,"start","common",0,i]
            alt=by_key[p,"alternating",o,n,i]
            writer.writerow([p,r["family"],r["case_id"],r["side"],r["view"],r["task"],o,n," | ".join(r["expected"]),
                             parent["generated"],alt["generated"],r["generated"],delta(alt["correct"],parent["correct"]),
                             delta(r["correct"], parent["correct"]),delta(r["correct"],alt["correct"]),
                             delta(r["field_correct"][0],alt["field_correct"][0]),
                             delta(r["field_correct"][1],alt["field_correct"][1]) if len(r["field_correct"])>1 else "",
                             alt["natural_eog"],r["natural_eog"]])
    summary = {}
    for domain, pairs in [("bell",["bell"]),("fresh",[p for p in pair_names if p != "bell"])]:
        if not pairs:
            continue
        complete_source=sum(all(t["correct"] for t in source[p].values()) for p in pairs)
        source_items=sum(t["correct"] for p in pairs for t in source[p].values())
        curves = []
        for s, o, step in sorted({(r["schedule"],r["order"],r["step"]) for r in all_items}):
            condition=[r for r in all_items if r["pair"] in pairs and (r["schedule"],r["order"],r["step"]) == (s,o,step)]
            retention=[r for r in condition if r["task"] == "retention"]
            by_view={}
            for v in ("teach","test"):
                questions=[r for r in condition if r["task"]=="two" and r["view"]==v]
                assert len(questions) == len(pairs)*2
                pattern=Counter()
                for p in pairs:
                    a,b=sorted([r for r in questions if r["pair"]==p],key=lambda r:r["side"])
                    common_worker=a["expected"][0] == b["expected"][0]
                    assert common_worker and a["expected"][1]!=b["expected"][1]
                    oa,ob=a["asserted"][1],b["asserted"][1]
                    if oa is None or ob is None:
                        pattern["one_or_more_missing_or_ambiguous"]+=1
                    elif oa == ob:pattern["same_object"]+=1
                    elif [oa,ob] == [a["expected"][1],b["expected"][1]]:pattern["correct_mapping"]+=1
                    elif [oa,ob] == [b["expected"][1],a["expected"][1]]:pattern["swapped_mapping"]+=1
                    else:raise ValueError("Unknown object assertion")
                by_view[v]=dict(questions=len(questions),complete_records=sum(r["correct"] for r in questions),
                        first_wrong_field_counts=dict(Counter(r["first_wrong_field"] or "all_correct" for r in questions)),
                        correct_worker=sum(r["field_correct"][0] for r in questions),correct_object=sum(r["field_correct"][1] for r in questions),
                        both_records_correct=sum(all(r["correct"] for r in questions if r["pair"]==p) for p in pairs),
                        natural_eog=sum(r["natural_eog"] for r in questions),object_mapping_counts=dict(pattern),
                        correct_worker_wrong_object=sum(r["field_correct"]==[True,False] for r in questions))
            curves.append(dict(schedule=s,order=o,step=step,retention_correct=sum(r["correct"] for r in retention),
                    retention_opportunities=len(retention),views=by_view))
        summary[domain]=dict(pairs=pairs,source_teaching_items_correct=source_items,
                           source_teaching_pairs_complete=complete_source,curves=curves)
    save(out/"descriptive-summary.json",summary)
    print(json.dumps({k:[v["source_teaching_items_correct"],v["source_teaching_pairs_complete"]] for k,v in summary.items()}))
if __name__ == "__main__":
    compute(sys.argv[1])
