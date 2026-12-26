"""Describe every measured parameter state without selecting a different checkpoint."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]
def describe(fit):
    ledger=defaultdict(list)
    for x in rows(fit/'steps.jsonl'):ledger[x['arm']].append((x['from'],x['a']['margin'],x['b']['margin']))
    for x in rows(fit/'diagnostics.jsonl'):
        if x['step']==96:ledger[x['arm']].append((96,x['a']['margin'],x['b']['margin']))
    out={}
    for arm,values in ledger.items():
        assert [k for k,_,_ in values]==list(range(97))
        passed=[k for k,a,b in values if a>0 and b>0]
        k,a,b=values[-1]
        # A's correct orientation is the negative of B's correct orientation.
        out[arm]=dict(n_states=len(values),both_correct_strings_preferred_count=len(passed),steps_both_correct_strings_preferred=passed,
            final_A_object_margin_on_id_A=a,final_A_object_margin_on_id_B=-b,
            final_id_separation=a+b,final_common_A_object_shift=(a-b)/2)
    checkpoints=set(out['preference-AB']['steps_both_correct_strings_preferred'])&set(out['preference-BA']['steps_both_correct_strings_preferred'])
    return dict(arms=out,steps_preference_separates_both_ids_in_both_orders=sorted(checkpoints),final_gate=json.loads((fit/'gate.json').read_text()))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--runs',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args()
    result={p.parent.name:describe(p.parent) for p in sorted(a.runs.glob('*/complete.json')) if (p.parent/'steps.jsonl').exists()}
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
