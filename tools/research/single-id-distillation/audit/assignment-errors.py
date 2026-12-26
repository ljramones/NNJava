"""Describe final free-answer errors without changing the strict document score."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def main(stage):
    groups = defaultdict(lambda: defaultdict(dict))
    for line in (ROOT/'score'/stage/'items.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['template'] not in ('listed','listed_rev','no_list') or r['arm']=='initial':
            continue
        if r['arm'] in ('ordinary','fivefold') and r['step'] != 96:
            continue
        group = groups[(r['arm'], r['order'])][(r['doc'], r['template'])]
        group[r['side']] = r
    summary = []
    for (arm, order), pairs in sorted(groups.items()):
        rs = [r for p in pairs.values() for r in p.values()]
        stats = dict(arm=arm, order=order, primary_replies=len(rs), strict_individual=sum(r['correct'] for r in rs),
                     worker_correct=sum(r['gold'][0] == r['extracted'][0] for r in rs),
                     object_correct=sum(r['gold'][1] == r['extracted'][1] for r in rs),
                     capped_replies=sum(r['stop']=='cap' for r in rs), paired_wordings=len(pairs),
                     both_correct=sum(p['a']['correct'] and p['b']['correct'] for p in pairs.values()),
                     same_named_object=sum(p['a']['extracted'][1] is not None and p['a']['extracted'][1] == p['b']['extracted'][1] for p in pairs.values()),
                     either_object_unresolved=sum(any(r['extracted'][1] is None for r in p.values()) for p in pairs.values()))
        summary.append(stats)
    with (ROOT/'audit'/(stage+'-assignments.csv')).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=summary[0],lineterminator='\n')
        out.writeheader()
        out.writerows(summary)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('development','reserved'))
    main(p.parse_args().stage)
