"""Export each scored comparison as one paired row for independent review."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    meta={r['pair']:r['family'] for r in map(json.loads,(ROOT/'data/keys.jsonl').read_text().splitlines())}
    source=ROOT/'score/results/pairs.jsonl'
    output=ROOT/'handoff/pair-answers.csv'
    with output.open('w',newline='') as dest:
        writer=None
        for r in map(json.loads,source.read_text().splitlines()):
            d={'document':meta[r['pair']],'arm':r['arm'],'template':r['template'],'complete_pair':r['both_correct'],
                       'identical_text_after_masking_ids':r['identical_masked_text']}
            for side in ['a','b']:
                q=r[side]
                for k,v in [('id',q['case_id']),('expected',' / '.join(q['gold'])),('actual',q['generated']),('worker_correct',q['worker_correct']),
                            ('object_correct',q['object_correct']),('asserted_assignments',json.dumps(q['explicit_relations'])),('answer_type',q['semantic_class']),('stop',q['stop'])]:
                    d[side+'_'+k]=v
            if writer is None:
                writer=csv.DictWriter(dest,fieldnames=list(d),lineterminator='\n')
                writer.writeheader()
            writer.writerow(d)
    print(output)
if __name__=='__main__':main()
