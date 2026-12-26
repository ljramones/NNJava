"""Verify the Step 29 review packet and recalculate its results using Python's standard library."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import zipfile


COLD_SCORE_FILES = (
    'blind-assertions.jsonl', 'blind-freeze.json', 'items.jsonl', 'pairs.jsonl',
    'scores.json', 'contrasts.json', 'workbook.json', 'decision.json',
)
DESCRIPTION_FILES = ('source-teachers.jsonl', 'field-and-token-differences.jsonl', 'descriptive-summary.json',
                     'per-case-contrasts.csv')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def valid_name(name):
    p = PurePosixPath(name)
    return bool(p.parts) and not p.is_absolute() and '..' not in p.parts and p.as_posix() == name and '\\' not in name


def unpack(archive, dest, location, index=None):
    with zipfile.ZipFile(archive) as z:
        members = z.namelist()
        require(len(members) == len(set(members)), f'Duplicate ZIP member in {archive}')
        require(all(valid_name(n) for n in members), f'Unexpected path in {archive}')
        manifest = {}
        for line in z.read('SHA256SUMS').decode('utf-8').splitlines():
            match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
            require(match is not None, 'Invalid checksum line')
            checksum, name = match.groups()
            require(name not in manifest, f'Duplicate checksum for {name}')
            manifest[name] = checksum
        require(set(members) == set(manifest) | {'SHA256SUMS'}, 'Manifest coverage differs from archive')
        if index is None:
            index = json.loads(z.read('files.json'))
        indexed = {name for name, meta in index.items() if meta['location'] == location}
        expected_members = indexed | ({'files.json'} if location == 'review.zip' else set())
        require(expected_members == set(manifest), f'File index differs from {location} manifest')
        for name, expected in manifest.items():
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with z.open(name) as source, target.open('xb') as output:
                for block in iter(lambda: source.read(2**20), b''):
                    h.update(block)
                    output.write(block)
            require(h.hexdigest() == expected, f'Checksum failed for {name}')
            if name in indexed:
                meta = index[name]
                require(meta['sha256'] == expected and meta['bytes'] == target.stat().st_size,
                        f'Index disagrees on size or digest for {name}')
    print(f'{archive.name}: verified {len(manifest)} files', flush=True)
    return index


def run(root, script, *args):
    result = subprocess.run([sys.executable, '-B', str(root / script), *map(str, args)],
                            cwd=root, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'{script} failed with exit {result.returncode}\n{result.stdout}\n{result.stderr}')


def regenerate(root, files, script, *args):
    # A generated result cannot pass simply because a previous output was present.
    expected = {}
    for path in files:
        require(path.is_file(), f'Missing archived result {path.relative_to(root)}')
        expected[path] = path.read_bytes()
        path.unlink()
    run(root, script, *args)
    for path, data in expected.items():
        require(path.is_file(), f'Missing recomputed result {path.relative_to(root)}')
        require(data == path.read_bytes(), f'Recomputed result differs for {path.relative_to(root)}')
    print(f'{script}: reproduced {len(files)} output files', flush=True)


def replay(root):
    r = root / 'replay'
    regenerate(root, [r/'results/analysis.json', r/'results/changes.tsv'], 'replay/verify.py', r)


def cold(root, full):
    fixed = root/'data/results/fixed/decision.json'
    require(fixed.is_file(), 'The compact review requires fixed-trajectory decisions and cold outputs')
    modes = ['fixed']
    if (root/'data/results/live/decision.json').is_file():
        modes.append('live')
    for mode in modes:
        output = root / 'data/results' / mode
        fresh = load(output / 'decision.json')['fresh_pairs']
        scope = ['--bell-only'] if fresh == 0 else []
        require(mode != 'fixed' or fresh == 4, 'Expected four fresh fixed-trajectory pairs')
        regenerate(root, [output/f for f in COLD_SCORE_FILES], 'data/score.py', mode, *scope)
        regenerate(root, [output/'representation.json'], 'data/representation.py', mode)
        if full and (output/'descriptive-summary.json').is_file():
            regenerate(root, [output/f for f in DESCRIPTION_FILES], 'data/describe.py', mode)


def group(root):
    output = root / 'recomputed-grouping.json'
    run(root, 'group/verify.py', '--runs', root/'runs', '--out', output)
    results = load(output)
    completed = {p.parent.name for p in (root/'runs').glob('*/complete.json')
                 if (p.parent/'terms.jsonl').is_file() or (p.parent/'answers.jsonl').is_file()}
    require(completed and completed == set(results), 'Incomplete grouping audit')
    candidates = [p for p in (root/'audit').glob('*.json') if isinstance(load(p), dict) and set(load(p)) == completed]
    if candidates:
        for path in candidates:
            require(load(path) == results, f'Recomputed grouping audit differs from {path.name}')
    print(f'group/verify.py: validated all {len(results)} fit and cold runs', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('review', type=Path, help='Compact Step 29 review ZIP')
    parser.add_argument('--local-evidence', type=Path, help='Optional separately archived raw fork logits and any additional ledgers')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='nnjava-step29-review-') as tmp:
        root = Path(tmp)
        index = unpack(args.review, root, 'review.zip')
        if args.local_evidence:
            unpack(args.local_evidence, root, 'local-evidence.zip', index)
        replay(root)
        captures = [f.parent for f in (root/'runs').glob('*/complete.json')]
        with_ledgers = bool(captures) and all(
            (p / ('positions.jsonl' if (p/'answers.jsonl').is_file() else 'terms.jsonl')).is_file()
            for p in captures)
        cold(root, with_ledgers)
        if with_ledgers:
            group(root)
        measurements = root/'audit/measurements.json'
        if measurements.is_file():
            regenerate(root, [measurements], 'audit/measurement_tables.py')
    print('Step 29 offline review passed.')


if __name__ == '__main__':
    main()
