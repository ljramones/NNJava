"""Verify a Step 30 review ZIP and independently regenerate the CPU-only results."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def safe_name(name):
    path = PurePosixPath(name)
    return bool(path.parts) and not path.is_absolute() and '..' not in path.parts and path.as_posix() == name and '\\' not in name


def unpack(path, root):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(set(names)) == len(names) and all(safe_name(n) for n in names), 'Duplicate or invalid ZIP paths')
        manifest = {}
        for line in z.read('SHA256SUMS').decode().splitlines():
            match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
            require(match is not None, 'Malformed SHA256SUMS line')
            checksum, name = match.groups()
            require(name not in manifest, f'Duplicate manifest entry {name}')
            manifest[name] = checksum
        require(set(names) == set(manifest) | {'SHA256SUMS'}, 'Manifest members and ZIP entries differ')
        for name, expected in manifest.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, target.open('xb') as sink:
                shutil.copyfileobj(source,sink)
            require(sha(target) == expected, f'Member hash mismatch: {name}')
        return len(manifest)


def run(root, script):
    job = subprocess.run([sys.executable, '-B', str(root / script)], cwd=root, text=True, capture_output=True)
    if job.returncode:
        raise RuntimeError(f'{script}: exit {job.returncode}\n{job.stdout}\n{job.stderr}')
    return job.stdout.strip()


def regenerate(root, script, paths):
    expected = {}
    for path in paths:
        f = root / path
        require(f.is_file(), f'Missing archived result {path}')
        expected[f] = sha(f)
        f.unlink()
    run(root, script)
    for f, checksum in expected.items():
        require(f.is_file() and sha(f) == checksum, f'Regenerated result differs: {f.relative_to(root)}')
    print(f'{script} reproduced {len(paths)} recorded outputs.', flush=True)


def check_freeze(root):
    freeze = json.loads((root / 'control/freeze.json').read_text())
    for name, expected in freeze['files'].items():
        require(safe_name(name) and sha(root / name) == expected, f'Pre-inference freeze mismatch for {name}')
    completed = json.loads((root / 'control/completed.json').read_text())
    phases = json.loads((root / 'control/hardware.json').read_text())['phases']
    require(completed['phases'] == 2 and completed['optimizer_steps'] == 0,'Unexpected hardware completion record')
    require([p['phase'] for p in phases] == ['anchors','clear'] and all(p['exit'] == 0 for p in phases),'Hardware stage exit/order')
    require(phases[0]['ended'] <= phases[1]['started'], 'Overlapping hardware phases')
    for name in ('anchors','clear'):
        folder = root / 'runs' / name
        meta = json.loads((folder/'complete.json').read_text())
        require(meta['exit'] == 0 and meta['native_work']['optimizer_steps'] == 0, 'Unexpected native work')
        require(sha(folder/'answers.jsonl') == meta['answers_sha256'], 'Cold answer hash mismatch')
        require(sha(folder/'positions.jsonl') == meta['token_ledger_sha256'], 'Cold per-token hash mismatch')
    return len(freeze['files'])


def verify(review):
    with tempfile.TemporaryDirectory(prefix='nnjava-step30-offline-') as tmp:
        root = Path(tmp)
        total = unpack(review, root)
        count = check_freeze(root)
        print(f'Verified {total} ZIP member hashes and {count} pre-inference freeze entries.', flush=True)
        regenerate(root, 'audit/anchors.py', ['audit/anchor-check.json'])
        regenerate(root, 'audit/native_evidence.py', ['audit/native-evidence.json'])
        run(root, 'score/test_blind.py')
        expected = ['cards.jsonl','strict-blind.jsonl','items.jsonl','pairs.jsonl','cells.jsonl',
                    'cells.csv','transitions.jsonl','decision.json']
        regenerate(root, 'score/analyze.py', ['score/results/' + n for n in expected])
        regenerate(root, 'score/readout.py', ['score/results/readout.md'])
        order_effects = ['score/results/order-effects.jsonl','score/results/order-effect-counts.jsonl']
        if any((root / name).is_file() for name in order_effects):
            regenerate(root, 'score/order_effect.py', order_effects)
        for script, files in [
            ('score/reader_check.py', ['score/reader-agreement.json','score/reader-disagreements.jsonl']),
            ('audit/paired_audit.py', ['audit/paired-audit.json']),
            ('audit/list_order.py', ['audit/list-order.json','audit/list-order.csv']),
        ]:
            if any((root / name).is_file() for name in files):
                regenerate(root, script, files)
        if (root/'handoff/pair-answers.csv').is_file():
            regenerate(root, 'handoff/export_pairs.py', ['handoff/pair-answers.csv'])
        decision = json.loads((root/'score/results/decision.json').read_text())
        require(decision['item_count'] == 288 and decision['pair_conditions'] == 144, 'Incomplete decision panel')
        print(f"Recalculated {decision['item_count']} responses and {decision['pair_conditions']} paired conditions.")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('review_zip', type=Path)
    verify(ap.parse_args().review_zip)
