"""Descriptive adapter-only margin at a teacher-prefix fork, with no model execution or fitting."""
import argparse
from array import array
from collections import defaultdict
from ctypes import c_float
import json
from pathlib import Path
from statistics import median
import struct
import sys


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def float_array(data, byteorder):
    out = array("f")
    out.frombytes(data)
    if sys.byteorder != byteorder:
        out.byteswap()
    return out


def dot32(a, b):
    """Products and partial sums round to binary32 in index order, as in Adapter.apply."""
    if len(a) != len(b):
        raise ValueError("Wrong vector lengths")
    value = 0.0
    for av, bv in zip(a, b):
        value = c_float(value + c_float(av * bv).value).value
    return value


def load_rows(path, token_ids):
    with path.open("rb") as fh:
        magic, width, vocab, rank, steps = struct.unpack(">5I", fh.read(20))
        assert (magic, width, vocab, rank) == (0x53323741,4096,128256,8)
        a = [float_array(fh.read(width * 4), "big") for _ in range(rank)]
        row_offset = fh.tell()
        b = []
        for token in token_ids:
            fh.seek(row_offset + token * 4 * rank)
            b.append(float_array(fh.read(rank * 4), "big"))
    return steps, a, b


def summarize(d):
    common = read(d / "common-prefix.json")
    states = [s for s in rows(d / "states.jsonl") if s["prefix"] == common["ids"]]
    assert len(states) == 2 and {s["side"] for s in states} == {0,1}
    states.sort(key=lambda s: s["side"])
    tok = [s["source_top"] for s in states]
    assert tok[0] != tok[1] and not any(s["eog"] for s in states), "No shared factual decision"
    cold = d.parent / (d.name + "-cold")
    train = rows(Path(read(d / "command.json")["input"]))
    eval_rows = rows(Path(read(cold / "command.json")["input"]))
    h = {}
    for r in eval_rows:
        if r["format"] == "retention":
            continue
        side = [e["case_id"] for e in train].index(r["case_id"])
        wording = "teaching" if train[side]["question"] == r["question"] else "heldout"
        assert (wording, side) not in h
        h[wording, side] = float_array((cold / "forced-features" / (r["id"] + ".f32")).read_bytes(), "little")
    assert set(h) == {(w,s) for w in ["teaching","heldout"] for s in [0,1]}
    meta = read(d / "complete.json")
    output = []
    for filename, checksum in sorted(meta["snapshots"].items()):
        path = d / filename
        if path.name == "start.bin" and path.parent.name != "alternating-AB":
            continue
        steps, a, b = load_rows(path, tok)
        margins = {}
        for (wording,side), hidden in h.items():
            z = [c_float(dot32(row, hidden) / 64.0).value for row in a]
            # In the runtime each quantity is added separately to a different base logit.
            # We deliberately report the difference of these pre-add terms.
            m = dot32(b[0], z) - dot32(b[1], z)
            if steps == 0:
                assert m == 0
            margins[wording,side] = m
        for wording in ["teaching", "heldout"]:
            margin_a, margin_b = [margins[wording, side] for side in [0,1]]
            output.append(dict(arm="start-common" if steps == 0 else path.parent.name, step=steps,
                               wording=wording, adapter_sha256=checksum,
                               margin_add_on_id_A=margin_a, margin_add_on_id_B=margin_b,
                               correct_signed_id_separation=margin_a-margin_b))
    return dict(mode=meta["mode"], common=common, fork=[dict(side=s["side"],token=s["source_top"],piece=s["source_piece"]) for s in states], values=output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["fixed", "live"], default="fixed")
    args = ap.parse_args()
    result = {}
    for d in sorted(args.runs.glob("*-" + args.mode)):
        if (d / "complete.json").exists() and (d.parent / (d.name+"-cold") / "complete.json").exists():
            result[d.name] = summarize(d)
    summary = {}
    for wording in ["teaching", "heldout"]:
        subset = [r for name,v in result.items() if not name.startswith("bell-") for r in v["values"]
                  if r["wording"] == wording and r["step"] == 96]
        if subset:
            separation = [r["correct_signed_id_separation"] for r in subset]
            common_shift = [(r["margin_add_on_id_A"] + r["margin_add_on_id_B"]) / 2 for r in subset]
            summary[wording] = dict(document_arm_settings=len(subset),
                                    same_sign_correction_count=sum(r["margin_add_on_id_A"] * r["margin_add_on_id_B"] > 0 for r in subset),
                                    correct_signed_id_separation_count=sum(x > 0 for x in separation),
                                    median_absolute_common_shift=median(map(abs, common_shift)),
                                    median_absolute_id_separation=median(map(abs, separation)),
                                    range_signed_id_separation=[min(separation), max(separation)])
    args.out.write_text(json.dumps({"definition": "The A-next-token minus B-next-token margin contributed by the adapter alone. Positive separation means the adapter distinguished the two IDs in the teacher direction for that wording. Raw base margins and generation behavior are separate quantities.", "fresh_final_summary": summary, "runs": result}, indent=2) + "\n")
