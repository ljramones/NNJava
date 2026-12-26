"""Verify the review ZIP and the original model, data and evaluator freeze using only Python."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verify_archive(archive):
    with ZipFile(archive) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f'Invalid CRC: {bad}')
        names = z.namelist()
        assert len(names) == len(set(names))
        assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names)
        hashes = {name: value for value, name in (
            line.split('  ', 1) for line in z.read('SHA256SUMS').decode().splitlines())}
        assert set(names) == set(hashes) | {'SHA256SUMS'}
        for name, expected in hashes.items():
            assert digest(z.read(name)) == expected, name
        for stage in ('qualify','evaluate'):
            plan = json.loads(z.read('control/'+stage+'-plan.json'))
            for name, expected in plan['files'].items():
                assert hashes[name] == expected, name
            rc = json.loads(z.read('control/'+stage+'-exit.json'))
            assert rc['exit'] == 0 and rc['command'] == plan['argv']
        qual = json.loads(z.read('runs/qualification.json'))
        assert qual['qualified']
        complete = json.loads(z.read('runs/complete.json'))
        assert hashes['runs/test.jsonl'] == complete['test_sha256']
        assert hashes['data/sealed/held.jsonl'] == complete['held_sha256']
        assert hashes['runs/calibration.json'] == complete['calibration_sha256']
        cal = json.loads(z.read('runs/calibration.json'))
        test = z.read('runs/test.jsonl').splitlines()
        assert len(test) == 96 * len(cal['arms']) == complete['test_rows']
        for line in test:
            assert json.loads(line)['started_utc'] >= cal['frozen_utc']
        print(f'{len(hashes)} file checksums, stage freezes, timing calibration and {len(test)} held-out records verified.')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('zip', type=Path)
    verify_archive(p.parse_args().zip)
