"""Write human-readable strict and descriptive tables from joined, frozen assessments."""
import json
from pathlib import Path
from blind import read_rows,TEMPLATES,ARMS
def esc(s):return s.replace('|','\\|').replace('\n','<br>').replace('\r','')
def docset(d):return ', '.join(d) if d else '—'
def render(root):
    out=root/'score/results';cells=read_rows(out/'cells.jsonl')
    idx={(r['arm'],r['template']):r for r in cells}
    pair=read_rows(out/'pairs.jsonl')
    pi={(r['arm'],r['template'],r['pair']):r for r in pair}
    decision=json.loads((out/'decision.json').read_text())
    lines=['# Cold pair results on four Step 29 documents','',
        'Each factual result requires both IDs to produce the unique correct worker and object. All 32-token-capped replies count. The 24 conditions per arm repeat the same four documents. The teacher receives the source.','',
        '| Model or schedule | Teaching | Original unseen | Minimal | Minimal reversed | Independent | Independent reversed |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        lines.append('| '+' | '.join([arm,*[f"{idx[arm,t]['complete_pairs']}/4" for t in TEMPLATES]])+' |')
    lines+=['','## Primary comparison on the clear variants','',
       '| Document | Joint B/A correct on | Untouched parent correct on | Joint B/A beyond parent in all four |',
       '|---|---|---|---|']
    for p,r in decision['secondary_evidence']['joint-BA'].items():
        lines.append('| '+' | '.join([p,docset(r['clear_passes']),docset(r['matched_parent_passes']),'yes' if r['robust_parent_exclusive_recovery'] else 'no'])+' |')
    lines+=['','## Which answers changed for joint B/A?','',
       'An assignment is counted as singular here when a blinded reading found exactly one definite worker/item association. Candidate names elsewhere in the reply count as mentions. Sibling text equality disregards only echoed opaque IDs.','',
       '| Wording | Workers right /8 | Objects right /8 | Singular /8 | Multiple assignments /8 | Mentions both workers and both items /8 | Same text /4 | Same object in two singular replies /4 | Capped /8 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for t in TEMPLATES:
        r=idx['joint-BA',t]
        lines.append('| '+' | '.join([t,*[str(r[k]) for k in ('worker_correct','object_correct','single','multiple','mentions_all_four','identical_text_pairs','same_single_object_pairs','capped')]])+' |')
    lines+=['','## Actual answers from the primary arm','',
       'Full outputs for the parent, all four saved schedules and the teacher appear in `pairs.jsonl`. Each pair records separate worker and object errors, termination, raw mentions, and positive assignments.','']
    for p in ('p1','p2','p3','p4'):
        gold=pi['joint-BA','teach',p]
        lines.extend([f'### {p}', '', 'Expected A: '+', '.join(gold['a']['gold'])+'. Expected B: '+', '.join(gold['b']['gold'])+'.','',
              '| Wording | ID A generated | ID B generated | Complete pair |','|---|---|---|---|'])
        for t in TEMPLATES:
            r=pi['joint-BA',t,p]
            lines.append('| '+' | '.join([t,esc(r['a']['generated']),esc(r['b']['generated']),'yes' if r['both_correct'] else 'no'])+' |')
        lines.append('')
    (out/'readout.md').write_text('\n'.join(lines).rstrip()+'\n')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    render(p.parse_args().root)
