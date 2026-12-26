"""Compare every historical generation token for token before permitting new prompts."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def index(p):
    out={}
    for l in p.read_text().splitlines():
        r=json.loads(l)
        key=r['id'],r['arm']
        if key in out:
            raise ValueError(f'Duplicate anchor {key}')
        out[key]=r
    return out
def compare(root):
    expected=index(root/'data/anchor-reference.jsonl')
    actual=index(root/'runs/anchors/answers.jsonl')
    assert len(expected)==len(actual)==80 and expected.keys()==actual.keys()
    errors=[];n=0
    for key,want in expected.items():
        got=actual[key]
        if got['emitted_ids']!=want['emitted_ids'] or got['stop']!=want['stop']:
            errors.append(key)
        n+=len(want['emitted_ids'])
    return dict(cases=len(expected),tokens=n,matching_cases=len(expected)-len(errors),mismatches=errors)
if __name__=='__main__':
    r=compare(ROOT)
    (ROOT/'audit/anchor-check.json').write_text(json.dumps(r,indent=2)+'\n')
    print(r)
    if r['mismatches']:raise SystemExit(1)
