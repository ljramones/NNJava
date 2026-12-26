"""Keep model factors local and produce an offline review packet with self-contained scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
OUT = Path.home() / 'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step34'
STUDY = ROOT / 'checkout/tools/research/single-id-distillation'
TOP = ('audit', 'bell', 'cold', 'control', 'data', 'fit', 'handoff', 'runs', 'score')

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def members():
    for name in TOP:
        for p in sorted((ROOT / name).rglob('*')):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(ROOT)
            if any(x.startswith('.') or x in ('__pycache__', 'scratch') for x in rel.parts):
                continue
            if p.suffix in ('.bin', '.gguf', '.jar', '.pyc', '.pending', '.zip', '.bundle'):
                continue
            if 'phases' in rel.parts and p.name in ('answers.jsonl', 'positions.jsonl'):
                continue  # Byte-identical rows are present in the consolidated answer and position ledgers.
            yield p, rel

def write_checkpoints():
    root = OUT / 'checkpoints'
    objects = root / 'objects'
    objects.mkdir(exist_ok=True, parents=True)
    inventory = []
    for receipt in sorted((ROOT / 'runs').glob('*-fit/complete.json')):
        states = json.loads(receipt.read_text()).get('snapshots', {})
        for key, expected in sorted(states.items()):
            p = receipt.parent / key
            if sha(p) != expected:
                raise ValueError(f'Adapter digest mismatch on {p}')
            dst = objects / (expected + '.bin')
            if not dst.exists():
                try:
                    os.link(p, dst)
                except OSError:
                    shutil.copy2(p, dst)
            if sha(dst) != expected:
                raise ValueError(f'Invalid checkpoint object {dst}')
            inventory.append(dict(checkpoint=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size, sha256=expected))
    manifest = json.dumps(inventory, indent=2) + '\n'
    (ROOT / 'audit/checkpoints.json').write_text(manifest)
    (root / 'index.json').write_text(manifest)

def copy_to_study():
    for p, rel in members():
        if p.suffix in ('.class', '.log') or p.name == 'revision.json':
            continue
        dst = STUDY / rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(p, dst)
    (STUDY / '.gitattributes').write_text('*.csv -text whitespace=cr-at-eol,-blank-at-eol\n*.tsv -text whitespace=cr-at-eol,-blank-at-eol\n*.jsonl -text\n')
    shutil.copyfile(ROOT / 'handoff/README.md', STUDY / 'README.md')

def packet():
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / 'NNJava-Step34-review.zip'
    tmp = dest.with_suffix('.pending')
    with ZipFile(tmp, 'w', ZIP_DEFLATED, compresslevel=8) as archive:
        sums = {}
        for p, rel in members():
            archive.write(p, rel.as_posix())
            sums[rel.as_posix()] = sha(p)
        archive.writestr('SHA256SUMS', ''.join(f'{h}  {k}\n' for k,h in sorted(sums.items())))
    tmp.replace(dest)
    digest = sha(dest)
    dest.with_suffix('.zip.sha256').write_text(f'{digest}  {dest.name}\n')
    bundle = ROOT / 'handoff/step34-research.bundle'
    shutil.copy2(bundle, OUT / bundle.name)
    report = (ROOT / 'handoff/report.md').read_text()
    for rel in re.findall(r'\]\(\.\./([^)]+)\)', report):
        dst = OUT / rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(ROOT / rel, dst)
    (OUT / 'report.md').write_text(report.replace('](../', ']('))
    print(json.dumps(dict(packet=str(dest), size=dest.stat().st_size, entries=len(sums), sha256=digest)))

if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('phase', choices=('checkpoints','source','packet'))
    {'checkpoints':write_checkpoints, 'source':copy_to_study, 'packet':packet}[arg.parse_args().phase]()
