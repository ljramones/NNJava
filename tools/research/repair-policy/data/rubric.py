"""Frozen model-blind scoring of a short, unrestricted, generated color assertion."""
import argparse
import collections
import json
import re
from pathlib import Path

COLORS = ("red", "blue", "green", "black")
COLOR_WORDS = re.compile(r"\b(red|blue|green|black)\b", re.I)
UNCERTAIN = re.compile(r"\b(?:no|not|never|wrong|incorrect|unknown|either|maybe|possibly|perhaps|probably|or|if|may|might|could|guess|unsure|unclear|think|seems?)\b|n['’]t\b",re.I)
PREFIX = re.compile(r"^(?:(?:the )?(?:answer|colour|color|correct answer)\s*:\s*)")
DIRECT = re.compile(r"^(?:(?:it['’]s|it is|it was|the answer is|the correct answer is|the colou?r is|my answer is|i choose|i pick)\s+)?(?:the\s+)?(red|blue|green|black)(?:\b.*)?$")
COPULA = re.compile(r"^the [a-z][a-z '’-]{0,64}\b(?:is|was|looks|has been painted|has been dyed) (?:painted |dyed |colou?red )?(red|blue|green|black)\b")


def extract_answer(generated, choices=COLORS):
    """Return one unambiguous asserted color, or None. Has no gold/arm argument."""
    if not isinstance(generated,str):
        raise TypeError("expected generated text")
    first_line=next((line.strip() for line in generated.splitlines() if line.strip()),"")
    fragment=re.split(r"[.!?;]",first_line,maxsplit=1)
    if len(fragment)>1 and first_line[len(fragment[0])]=="?":
        return None
    clause=fragment[0].strip(" \t\"'`“”‘’[]()*").casefold()
    clause=PREFIX.sub("",clause).strip("\"'“” ")
    if not clause or UNCERTAIN.search(clause):
        return None
    mentioned=set(COLOR_WORDS.findall(clause))
    if len(mentioned)!=1:
        return None
    color=next(iter(mentioned))
    if color not in choices:
        return None
    match=DIRECT.match(clause) or COPULA.match(clause)
    if match is None or match.group(1)!=color:
        return None
    # A comparative, juxtaposition, or uncompleted negative is not a single color answer.
    if re.search(r"\b(?:but|except|rather|than|without|instead)\b",clause):
        return None
    return color


def score_generated(generated,answer):
    if answer not in COLORS:
        raise ValueError("unexpected gold color")
    return extract_answer(generated)==answer


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases")
    p.add_argument("--predictions",help="JSONL with id, generated string, and an optional arm label")
    p.add_argument("--output",help="Emit model-blind adjudication plus complete-pair counts as JSON")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        cases={
            " blue":"blue", "Red. The other box is green.":"red","\n The case is black.":"black",
            "The answer is green":"green","Answer: RED":"red","It was blue":"blue",
            "The color is green":"green", "The frame was painted blue":"blue",
            "not blue":None,"green or red":None,"red?":None,"Maybe blue":None,"blue is incorrect":None,
            "I think red":None,"Blue rather than":None,"red and green":None,"":None,
            "The box is not green":None,"The first option is wrong":None, "Question: blue?":None,
            "black. The sky is blue":"black","red and black.":None,
        }
        for sample,want in cases.items():
            assert extract_answer(sample)==want,(sample,extract_answer(sample),want)
        print(f"{len(cases)} rubric tests passed")
    if not a.cases and not a.predictions and a.self_test:
        return
    if not (a.cases and a.predictions and a.output):
        p.error("provide --cases, --predictions, and --output")
    records=lines(a.cases)
    case_by={r["id"]:r for r in records}
    assert len(case_by)==len(records) and case_by
    preds=lines(a.predictions)
    assert preds
    # Blind, text-only parser has no access to any gold answer, identity or condition.
    decision={s:extract_answer(s) for s in sorted({r["generated"] for r in preds})}
    by_arm=collections.defaultdict(dict)
    for r in preds:
        assert r["id"] in case_by
        arm=r.get("arm","default")
        assert r["id"] not in by_arm[arm], (arm,r["id"])
        by_arm[arm][r["id"]]=decision[r["generated"]]
    summary={}
    for arm,items in sorted(by_arm.items()):
        assert set(items)==set(case_by), f"incomplete predictions for {arm}"
        by_pair=collections.defaultdict(dict)
        for key,observed in items.items():
            r=case_by[key]
            tag=(r["split"],r["family"],r["problem"],r["partition"],r["rendering"],r["pair_id"])
            assert r["side"] not in by_pair[tag]
            by_pair[tag][r["side"]]=observed==r["answer"]
        assert all(set(p)=={"a","b"} for p in by_pair.values())
        summary[arm]=[dict(split=s,family=f,problem=p,partition=part,rendering=render,pair_id=pid,
                           correct_items=sum(c.values()),complete=all(c.values()))
                      for (s,f,p,part,render,pid),c in sorted(by_pair.items())]
    Path(a.output).write_text(json.dumps(dict(blind_assertions=decision,paired=summary),sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    main()
