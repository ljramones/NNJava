"""Join post-freeze token comparisons to the separately blinded assignment grades."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def summarize(stage):
    folder = HERE / stage
    items = [json.loads(s) for s in (ROOT / 'score' / stage / 'items.jsonl').read_text().splitlines()]
    labels = {(r['doc'], r['id'], r['arm'], r['order'], int(r['step'])):r['correct'] for r in items}
    by = defaultdict(Counter)
    changed = []
    with (folder/'student-first-divergence.csv').open() as f:
        for r in csv.DictReader(f):
            doc, ident, order, step = r['document'], r['id'], r['order'], int(r['step'])
            ordinary = labels[doc, ident, 'ordinary', order, step]
            five = labels[doc, ident, 'fivefold', order, step]
            group = 'retention' if r['wording'] == 'retention' else 'assignment'
            key = (group, step, order)
            counts = by[key]
            counts['responses'] += 1
            counts['same_output'] += r['identical_ids_and_stop'] == 'True'
            counts['both_right'] += ordinary and five
            counts['both_wrong'] += not ordinary and not five
            counts['newly_right'] += five and not ordinary
            counts['newly_wrong'] += ordinary and not five
            if ordinary != five:
                assert r['identical_ids_and_stop'] == 'False'
                changed.append(dict(doc=doc, id=ident, wording=r['wording'], order=order, step=step,
                                  outcome='rescued' if five else 'spoiled',
                                  divergence=r['first_difference_zero_based'],
                                  ordinary_piece=r['ordinary_at_difference'], fivefold_piece=r['fivefold_at_difference'],
                                  ordinary_reply=r['ordinary_reply'], fivefold_reply=r['fivefold_reply']))
    out = {f'{g}/{s}/{o}':dict(c) for (g,s,o), c in sorted(by.items())}
    (folder/'blind-outcome-changes.json').write_text(json.dumps(out, indent=2)+'\n')
    with (folder/'blind-outcome-changes.csv').open('w',newline='') as f:
        names = ['doc','id','wording','order','step','outcome','divergence','ordinary_piece','fivefold_piece','ordinary_reply','fivefold_reply']
        writer = csv.DictWriter(f, fieldnames=names, lineterminator='\n')
        writer.writeheader()
        writer.writerows(changed)
    print(json.dumps(out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('development','reserved'))
    summarize(parser.parse_args().stage)
