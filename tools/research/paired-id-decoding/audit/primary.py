"""Align unconstrained primary replies with the fixed candidate trajectories and the ordinary controls."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(path):return [json.loads(line) for line in (ROOT/path).read_text().splitlines()]
def main():
    ledgers={};words=['teaching','clear1']
    for r in read('free/out/positions.jsonl'):
        key=r['id'],r['head'],r['mode']
        ledgers.setdefault(key,[]).append(r)
    output=[]
    for head in ['parent','kl','preference']:
        for w in words:
            for side in 'ab':
                name=f'bell-{side}-{w}';o=ledgers[name,head,'ordinary'];a=ledgers[name,head,'paired']
                assert all(r['pos']==j for seq in (o,a) for j,r in enumerate(seq))
                correct=[96447,5097,279]+([1206,3183,13] if side=='a' else [1589,72455,13])+[128009]
                def first(x,y):
                    for i,(v,k) in enumerate(zip(x,y)):
                        if v!=k:return i
                    return min(len(x),len(y)) if len(x)!=len(y) else None
                ids=[r['token'] for r in a];d=first([r['token'] for r in o],ids);wrong=first(correct,ids)
                output.append(dict(head=head,wording=w,side=side,matched_forced_opening=ids[:3]==correct[:3],
                                   first_change_vs_ordinary_zero_based=d,ordinary_piece=o[d]['token_piece'] if d is not None and d<len(o) else '',
                                   paired_piece=a[d]['token_piece'] if d is not None and d<len(a) else '',
                                   first_difference_from_literal_correct_zero_based=wrong,
                                   actual_piece_there=a[wrong]['token_piece'] if wrong is not None and wrong<len(a) else '',
                                   generated_literal_correct_and_end=wrong is None))
    with (ROOT/'audit/primary-paths.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=output[0],lineterminator='\n');wr.writeheader();wr.writerows(output)
if __name__=='__main__':main()
