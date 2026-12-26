"""Independently rederive Step 25's reproduction gate from per-item records."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(old, measured):
    record = {name: digest(measured / name) for name in ['tokens.jsonl','loop2.jsonl','loop4.jsonl','loop8.jsonl']}
    assert record == {name: digest(old/name) for name in record}
    scores = {}
    full_pair_sets = []
    item_sets = []
    for depth in (2,4,8):
        entries = [r for r in rows(measured/f'loop{depth}.jsonl') if r['task']=='two_hop']
        grouped = collections.defaultdict(list)
        winners = set()
        ties = []
        for row in entries:
            options = row['candidate_logits']
            winner = max(('red','blue','green','black'), key=options.__getitem__)
            assert winner == row['choice']
            if sum(v==options[winner] for v in options.values()) > 1:
                ties.append(row['id'])
            correct = winner == row['gold']
            grouped[row['pair']].append(correct)
            if correct:
                winners.add(row['id'])
        assert all(len(values)==2 for values in grouped.values())
        solved = {pair for pair,values in grouped.items() if all(values)}
        full_pair_sets.append(solved)
        item_sets.append(winners)
        scores[depth] = dict(correct_items=len(winners), total_items=len(entries), complete_pairs=len(solved), total_pairs=len(grouped), tied_items=ties)
    assert [(d['correct_items'],d['complete_pairs']) for d in scores.values()]==[(8,0),(21,7),(18,6)]
    assert (len(set.union(*item_sets)),len(set.union(*full_pair_sets)))==(23,8)
    return dict(prediction_records=sum(len(rows(measured/f'loop{d}.jsonl')) for d in (2,4,8)),token_records=len(rows(measured/'tokens.jsonl')),hashes=record,two_hop=scores,hindsight_complete_pairs=8,hindsight_correct_items=23)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('archived', type=Path); p.add_argument('measured', type=Path); p.add_argument('result', type=Path)
    a=p.parse_args()
    a.result.write_text(json.dumps(verify(a.archived,a.measured),indent=2)+'\n')
