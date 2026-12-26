"""Describe all pre-update states, with one coordinate for common preference and one for ID separation."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def rows(path):return [json.loads(line) for line in path.read_text().splitlines()]
def main():
    result={}
    for fit in sorted((ROOT/'runs').glob('*-fit')):
        if not (fit/'gate.json').is_file():continue
        states={(r['arm'],r['from']):(r['a']['margin'],r['b']['margin']) for r in rows(fit/'steps.jsonl')}
        states.update({(r['arm'],96):(r['a']['margin'],r['b']['margin']) for r in rows(fit/'diagnostics.jsonl') if r['step']==96})
        study={}
        for l in ('kl','preference'):
            passed={}
            for o in ('AB','BA'):
                which=l+'-'+o
                passed[o]=[i for i in range(97) if all(x>0 for x in states[which,i])]
                a,b=states[which,96]
                study[which]=dict(both_records_preferred_at_steps=passed[o],count=len(passed[o]),
                                 final_clapper_vs_cradle_offset=(a-b)/2,final_between_id_log_odds_separation=a+b)
            study[l+'_passes_both_orders_same_step']=sorted(set(passed['AB'])&set(passed['BA']))
        result[fit.name]=study
    (ROOT/'audit/trajectory.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
