"""Exact feasible intervals for a shared shift to the clapper first-piece logit, with other logits fixed.

Computes a counterfactual inequality only at the measured forced prefix. No parameter is selected.
Independent of any change this intervention might cause at other vocabulary positions or earlier in an answer.
"""
import csv
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT/'head/out/forks.jsonl'
TARGET = ROOT/'analysis/shared-offset.csv'
CL, CR = 1206, 1589
def run():
    ledger = [json.loads(line) for line in FILES.read_text().splitlines()]
    groups = {}
    for r in ledger:
        _,side,word = r['id'].split('-',2)
        groups.setdefault((r['arm'],r['order'],r['step'],word),{})[side]=r
    rows = []
    for (arm,order,step,word),sides in sorted(groups.items()):
        a,b = sides['a'],sides['b']
        # In A the shift has to put CL above every other vocabulary token.
        low=a['cl_best_other_logit']-a['measured_cl']
        # In B every token except CL is unchanged. CR already has to lead these.
        cr_leads_unchanged=b['cl_best_other']==CR
        high=b['measured_cr']-b['measured_cl']
        rows.append(dict(arm=arm,order=order,step=step,wording=word,
                         lower_exclusive_to_solve_a=low,upper_exclusive_to_preserve_b=high,
                         b_cradle_leads_unchanged_vocabulary=cr_leads_unchanged,
                         feasible_on_pair=cr_leads_unchanged and low<high))
    with TARGET.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
    summaries=[]
    for h,g in itertools.groupby(rows,key=lambda r:(r['arm'],r['order'],r['step'])):
        cells=list(g); lo=max(c['lower_exclusive_to_solve_a'] for c in cells)
        hi=min(c['upper_exclusive_to_preserve_b'] for c in cells)
        summaries.append(dict(arm=h[0],order=h[1],step=h[2],per_wording_possible=sum(c['feasible_on_pair'] for c in cells),
                              intersection_lower=lo,intersection_upper=hi,all_six_feasible=all(c['feasible_on_pair'] for c in cells) and lo<hi))
    assert len(rows)==54 and len(summaries)==9
    (ROOT/'analysis/shared-offset.json').write_text(json.dumps(summaries,indent=2)+'\n')
if __name__=='__main__':run()
