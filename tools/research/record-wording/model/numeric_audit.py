"""Compare every anchor logit digest and audit equal-prefix frozen forwards across all arms."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from phase import PAIRS, ROOT, rows, save, verify_results


def historical(archive):
    result = {}
    ledger_hashes = {}
    with ZipFile(archive) as old:
        manifest = {name:key for key,name in (r.split('  ',1) for r in old.read('SHA256SUMS').decode().splitlines())}
        for pair in PAIRS:
            path = 'runs/' + pair + '-fixed-cold/positions.jsonl'
            payload = old.read(path)
            actual = hashlib.sha256(payload).hexdigest()
            if actual != manifest[path]:
                raise ValueError(f'Damaged predecessor {path}')
            ledger_hashes[path] = actual
            for line in payload.splitlines():
                r = json.loads(line)
                if r['step'] not in (0,96) or not r['id'].startswith(pair + '-'):
                    continue
                id_ = r['id'].removesuffix('-test') + '-original' if r['id'].endswith('-test') else r['id']
                arm = 'parent' if r['step'] == 0 else r['schedule'] + '-' + r['order']
                key = id_, arm, r['pos']
                if key in result:
                    raise ValueError(f'Duplicate predecessor position {key}')
                result[key] = (r['token'],r['eog'],r['base_sha256'],r['student_sha256'])
    return result, ledger_hashes


def audit(root, archive):
    old, ledger_hashes = historical(archive)
    groups = {}
    for stage in ('anchors','clear'):
        run = root / 'runs' / stage
        jobs = [r.split('\t') for r in (run/'jobs.tsv').read_text().splitlines()]
        verified = verify_results(run, jobs)
        ledger = rows(run/'positions.jsonl')
        if stage == 'anchors':
            current = {(r['id'],r['arm'],r['pos']):(r['token'],r['eog'],r['base_sha256'],r['student_sha256'])
                       for r in ledger}
            if current != old:
                raise ValueError(f'{sum(current.get(k) != v for k,v in old.items())} historical position mismatches')
        # Siblings have different ID tokens. Only the prompt/ID and emitted prefix can define a repeated frozen input.
        prior = {}
        histories = {}
        hits = Counter()
        for r in ledger:
            key = r['id'],r['arm']
            history = histories.setdefault(key,[])
            if len(history) != r['pos']:
                raise ValueError('Position ledger is unordered')
            condition = r['id'],r['arm']=='teacher',tuple(history)
            if condition in prior:
                if r['base_sha256'] != prior[condition]:
                    raise ValueError(f'Frozen base changed on identical tokens: {condition}')
                hits['repeated'] += 1
            else:
                prior[condition] = r['base_sha256']
            history.append(r['token'])
        groups[stage] = dict(**verified,positions=len(ledger),distinct_base_prefixes=len(prior),
                             equal_prefix_base_hash_matches=hits['repeated'])
    return dict(anchors_full_vocabulary_vector_comparisons=2*len(old),
                vectors_per_position=['frozen base','adapted or zero-adapter student'],
                matching_archived_anchor_positions=len(old),step29_position_ledger_sha256=ledger_hashes,
                stages=groups, optimizer_steps=0)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--step29-review',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    results=audit(args.root, args.step29_review)
    save(args.out,results)
    print(f"Verified historical anchor positions: {results['matching_archived_anchor_positions']}")
