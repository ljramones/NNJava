"""Reproduce the Step 34 decision from the compact packet on a machine without the model."""
import argparse
import hashlib
import json
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def verify(packet):
    with TemporaryDirectory() as work:
        root = Path(work)
        with ZipFile(packet) as z:
            manifest = {name: h for h, name in (line.split('  ', 1) for line in z.read('SHA256SUMS').decode().splitlines())}
            assert len(z.infolist()) == len(manifest) + 1 and set(z.namelist()) == set(manifest) | {'SHA256SUMS'}
            for name, h in manifest.items():
                rel = Path(name)
                assert not rel.is_absolute() and '..' not in rel.parts
                content = z.read(name)
                assert hashlib.sha256(content).hexdigest() == h, name
                dst = root / rel
                dst.parent.mkdir(exist_ok=True, parents=True)
                dst.write_bytes(content)
        seal = read(root / 'control/frozen.json')
        assert all(digest(root / f) == h for f, h in seal['files'].items())
        gate = read(root / 'control/development-gate.json')
        stages = ['development'] + (['reserved'] if gate['release_reserved'] else [])
        def call(*args):
            run([sys.executable, '-B', *args], cwd=root, stdout=sys.stdout, check=True)
        for stage in stages:
            for doc in read(root / 'data' / (stage+'-manifest.json'))['documents']:
                call('cold/verify.py', f'runs/{doc}-cold')
                cold = root/'runs'/(doc+'-cold')
                receipts = read(cold/'restarts.json')
                for name in ('positions.jsonl','answers.jsonl'):
                    slices = {r['stage']:hashlib.sha256() for r in receipts}
                    for raw in (cold/name).read_bytes().splitlines(keepends=True):
                        row = json.loads(raw)
                        arm = row['arm']
                        group = 'teacher' if arm in ('teacher1','teacher5') else 'source' if arm=='source' else str(row['step'])
                        slices[group].update(raw)
                    for r in receipts:
                        assert slices[r['stage']].hexdigest() == r['files'][r['attempt']+'/'+name]
                receipt = read(cold/'complete.json')
                assert digest(root/'runs'/(doc+'-fit')/'complete.json') == receipt['fit_receipt_sha256']
                assert digest(root/'data'/doc/'eval.jsonl') == receipt['dataset_sha256']
            call('score/score.py', 'blind', stage)
            call('score/score.py', 'evaluate', stage)
            call('score/diagnostics.py', stage)
            call('audit/assignment-errors.py', stage)
            assignment_table = f'audit/{stage}-assignments.csv'
            assert digest(root/assignment_table) == manifest[assignment_table]
            call('cold/diagnostics/readout.py', stage)
            call('cold/diagnostics/teaching-replay.py', stage)
            for path in (root / 'cold/diagnostics' / stage).iterdir():
                if path.is_file():
                    assert digest(path) == manifest[path.relative_to(root).as_posix()], path
            for path in (root / 'score' / stage).iterdir():
                if path.is_file():
                    assert digest(path) == manifest[path.relative_to(root).as_posix()], path
        call('fit/audit.py')
        call('audit/decision.py')
        for path in [*(root/'fit/analysis').glob('*'), root/'audit/decisions.json']:
            assert digest(path) == manifest[path.relative_to(root).as_posix()], path
        stages_log = [json.loads(line) for line in (root/'control/stages.jsonl').read_text().splitlines()]
        assert all(r['exit']==0 for r in stages_log)
        assert all(a['ended'] <= b['started'] for a,b in zip(stages_log,stages_log[1:]))
        assert seal['utc'] < next(x['started'] for x in stages_log if x['stage']=='d1-fit')
        assert digest(root/'score/development/verdict.json') == gate['verdict_sha256']
        assert gate['release_reserved'] == read(root/'control/hardware-complete.json')['release_reserved']
        reference = read(root/'bell/reference.json')
        for ledger in ('positions', 'answers'):
            recorded = [json.loads(line) for line in (root/'bell/out'/(ledger+'.jsonl')).read_text().splitlines()]
            if ledger == 'answers':
                for row in recorded:
                    row.pop('elapsed_ns')
            assert recorded == reference[ledger]
        assert read(root/'bell/out/checks.json')['triplet_reproduced']
        for record in read(root/'audit/checkpoints.json'):
            path = Path(record['checkpoint'])
            receipt = read(root / path.parents[1] / 'complete.json')
            assert record['sha256'] == receipt['snapshots'][(Path(path.parent.name)/path.name).as_posix()]
        print(f'Verified {len(manifest)} archive entries, {len(seal["files"])} frozen inputs, and {len(stages_log)} sequential hardware stages. Decision reproduced.')

if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('packet', type=Path)
    verify(arg.parse_args().packet)
