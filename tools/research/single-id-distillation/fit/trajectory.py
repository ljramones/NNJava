"""Compare naturally generated teaching answers with the exact source paths used to fit the students."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'fit/analysis'
PHASES = ('0', '48', '96', 'teacher')

def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def compare(doc, source, trajectory):
    row = source[trajectory['side']]
    correct = row['emitted_ids']
    actual = trajectory['emitted_ids']
    upto = min(len(correct), len(actual))
    first = next((i for i in range(upto) if correct[i] != actual[i]), upto)
    exact = correct == actual
    object_ix = row['object_ix']
    shared_opening = object_ix is not None and len(actual) > object_ix and actual[:object_ix] == correct[:object_ix]
    if exact:
        stage = 'full source answer including stop'
    elif object_ix is None:
        stage = 'no common canonical object opening'
    elif first < object_ix:
        stage = 'changed before object'
    elif first == object_ix:
        stage = 'changed at first object piece'
    else:
        stage = 'changed after first object piece'
    return dict(document=doc, side=trajectory['side'], arm=trajectory['arm'], order=trajectory['order'], step=trajectory['step'],
                source_answer=row['generated'], generated=trajectory['generated'], stop=trajectory['stop'], exact_source_tokens=exact,
                source_first_object_position=object_ix, reached_source_opening=shared_opening,
                correct_object_piece_if_opening_reached=correct[object_ix] == actual[object_ix] if shared_opening else None,
                first_differing_position=None if exact else first, first_divergence=stage)

def main():
    results = []
    for fit in sorted((ROOT/'runs').glob('*-fit')):
        receipt = fit/'complete.json'
        if not receipt.exists() or not json.loads(receipt.read_text())['source_pass']:
            continue
        doc = fit.name.removesuffix('-fit')
        paths = read_rows(fit/'paths.jsonl')
        source_rows = json.loads((fit/'source.json').read_text())['rows']
        source = {}
        for side, path in enumerate(paths):
            r = source_rows[side].copy()
            n = len(path['prefix_ids'])
            r['object_ix'] = n if r['emitted_ids'][:n+1] == path['prefix_ids']+path['correct_ids'][:1] else None
            source[path['side']] = r
        for phase in PHASES:
            base = ROOT/'runs'/f'{doc}-cold'/'phases'/phase
            if not (base/'receipt.json').exists():
                continue
            details = json.loads((base/'receipt.json').read_text())
            attempt = details['attempt']
            path = base/Path(attempt).name/'answers.jsonl'
            for row in read_rows(path):
                if row['template'] == 'teaching':
                    results.append(compare(doc,source,row))
    if results:
        with (OUT/'student-teaching-trajectories.csv').open('w',newline='') as f:
            out = csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
            out.writeheader()
            out.writerows(results)
        print(f'{len(results)} completed cold-evaluation teaching answers compared to their natural source paths')
if __name__ == '__main__':
    main()
