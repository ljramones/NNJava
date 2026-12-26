"""Recompute document promotion, net pair and individual changes from cold free predictions."""
import csv
import json
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
VIEWS = ('listed', 'listed_rev', 'no_list')

def read(p):
    return json.loads(p.read_text())

def recount(stage):
    folder = ROOT / 'score' / stage
    declared = read(folder / 'verdict.json')
    rows = [json.loads(line) for line in (folder / 'items.jsonl').read_text().splitlines()]
    by_key = {(r['doc'], r['arm'], r['order'], r['step'], r['id']): r for r in rows}
    assert len(by_key) == len(rows) == declared['free_answers']
    docs = declared['document_ids']
    source = {doc: read(ROOT / 'runs' / (doc + '-fit') / 'source.json')['passed'] for doc in docs}
    summary = []
    progress = []
    for order in ('AB', 'BA'):
        student = {(arm, step): [] for arm in ('ordinary', 'fivefold') for step in (0, 48, 96)}
        changes = Counter()
        individual = Counter()
        retention = Counter()
        for doc in docs:
            if not source[doc]:
                continue
            keys = [r for r in rows if r['doc'] == doc and r['arm'] == 'initial']
            def responses(arm, step):
                a, o = ('initial', 'shared') if step == 0 else (arm, order)
                return [by_key[doc, a, o, step, i['id']] for i in keys]
            for arm, step in student:
                rs = responses(arm, step)
                assert len(rs) == 14
                primary = [i for i in rs if i['template'] in VIEWS]
                assert len(primary) == 6 and len({(i['template'],i['side']) for i in primary}) == 6
                for r in rs:
                    assert r['correct'] == (r['strict_assignment'] and r['stop']=='eog')
                if all(i['correct'] for i in primary):
                    student[arm, step].append(doc)
                if step == 96:
                    individual[arm] += sum(i['correct'] for i in primary)
                    for r in rs:
                        if r['template'] == 'retention':
                            retention[arm] += int(r['correct'])
            for left, right in zip(responses('ordinary', 96), responses('fivefold', 96), strict=True):
                assert left['id'] == right['id']
                if left['correct'] != right['correct']:
                    changes[(left['template'], 'gain' if right['correct'] else 'loss')] += 1
        gains = sorted(set(student['fivefold', 96]) - set(student['ordinary', 96]))
        losses = sorted(set(student['ordinary', 96]) - set(student['fivefold', 96]))
        expected = declared['orders'][order]
        assert gains == expected['document_gains'] and losses == expected['document_losses']
        assert len(student['fivefold', 96]) == expected['fivefold'] and len(student['ordinary', 96]) == expected['ordinary']
        assert changes['retention','loss'] == expected['new_control_failures']
        for (arm, step), passed in student.items():
            progress.append(dict(order=order, arm=arm, step=step, passed=passed, total_documents=len(docs)))
        record = dict(order=order, ordinary=student['ordinary', 96], fivefold=student['fivefold', 96], gains=gains, losses=losses,
                      primary_individual_correct={a:individual[a] for a in ('ordinary','fivefold')},
                      primary_individual_denominator=6*sum(source.values()), retention_correct={a:retention[a] for a in ('ordinary','fivefold')},
                      retention_denominator=6*sum(source.values()), primary_individual_gained=sum(changes[w,'gain'] for w in VIEWS),
                      primary_individual_lost=sum(changes[w,'loss'] for w in VIEWS),
                      retention_new_failures=changes['retention','loss'], retention_rescues=changes['retention','gain'])
        summary.append(record)
    qualifies = all(len(s['gains']) - len(s['losses']) >= (1 if stage=='development' else 2) and
                    (stage=='development' or len(s['fivefold']) >= 4 and s['retention_new_failures']==0) for s in summary)
    assert qualifies == declared['qualifies']
    return dict(stage=stage, rows=len(rows), measured=len(docs), qualifies=qualifies, final=summary, checkpoints=progress)

def main():
    hardware = read(ROOT / 'control/hardware-complete.json')
    stages = ['development'] + (['reserved'] if hardware['release_reserved'] else [])
    expected = {'d' + str(i) for i in range(1, 5)}
    if hardware['release_reserved']:
        expected.update('r'+str(i) for i in range(1,9))
    assert {p.name.removesuffix('-fit') for p in (ROOT/'runs').glob('*-fit')} == expected
    if not hardware['release_reserved']:
        assert not (ROOT/'data/reserved-manifest.json').exists()
        assert not any((ROOT/'data').glob('r[1-8]'))
    values = [recount(stage) for stage in stages]
    assert values[0]['qualifies'] == hardware['release_reserved']
    (ROOT/'audit/decisions.json').write_text(json.dumps(values, indent=2)+'\n')

if __name__ == '__main__':
    main()
