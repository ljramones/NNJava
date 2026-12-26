"""Archive Step 29 locally. The small review and full evidence share an audited file index."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = Path.home() / 'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step29'
STUDY = ROOT / 'checkout/tools/research/record-interference'
PARTS = ('audit', 'control', 'data', 'group', 'replay', 'runs', 'handoff')
SOURCE_EXT = {'.java', '.py', '.md'}

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def files():
    for part in PARTS:
        for p in sorted((ROOT / part).rglob('*')):
            if (not p.is_file() or p.is_symlink() or '__pycache__' in p.parts or
                'classes' in p.parts or p.suffix in ('.pyc', '.class') or
                p.name.endswith(('.request.json','.running.json')) or p.name == 'grouping-partial.json' or p.stat().st_size == 0):
                continue
            yield p

def compact(p):
    rel = p.relative_to(ROOT)
    if p.suffix == '.bin' or p.name.endswith('.logits.f32'):
        return False
    return True

def git_sources():
    for p in files():
        rel = p.relative_to(ROOT)
        include = p.suffix in SOURCE_EXT
        if rel.parts[0] == 'data':
            include |= len(rel.parts) < 4 or p.name in ('decision.json', 'contrasts.json', 'representation.json', 'wording-audit.json')
        if rel.parts[0] in ('group','replay'):
            include |= p.name in ('pinned-runtime.json','runtime.json','reference-sha256.json') or 'reference' in rel.parts
        if rel.parts[0] == 'audit':
            include = p.stat().st_size < 200000 and p.suffix in ('.md','.py','.json','.tsv','.csv')
        if rel.parts[0] == 'handoff':
            include = p.suffix in SOURCE_EXT
        if include:
            dst = STUDY / rel
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(p,dst)

def publish():
    DEST.mkdir(exist_ok=True, parents=True)
    entries = list(files())
    all_files = {}
    raw_files = {}
    review = {}
    for p in entries:
        name = p.relative_to(ROOT).as_posix()
        key = sha(p)
        size = p.stat().st_size
        if p.suffix == '.bin':
            rel = Path('checkpoints/objects') / (key + '.bin')
            dst = DEST/rel
            dst.parent.mkdir(exist_ok=True, parents=True)
            if not dst.exists():
                try:
                    os.link(p, dst)
                except OSError:
                    shutil.copyfile(p, dst)
            if dst.stat().st_size != size or sha(dst) != key:
                raise RuntimeError(f'Checkpoint mismatch {name}')
            location = str(rel)
        elif compact(p):
            review[name] = p
            location = 'review.zip'
        else:
            raw_files[name] = p
            location = 'local-evidence.zip'
        all_files[name] = dict(bytes=size, sha256=key, location=location)
    index = DEST/'files.json'
    index.write_text(json.dumps(all_files,indent=2,sort_keys=True)+'\n')
    review['files.json'] = index
    small = archive(DEST/'NNJava-Step29-review.zip', review)
    archive(DEST/'NNJava-Step29-local-evidence.zip',raw_files)
    if small > 4000000:
        raise RuntimeError(f'Review ZIP is too large for handoff ({small} bytes)')
    for name in ('handoff/README.md','handoff/method.md','handoff/checkpoint-tables.md','replay/report.md'):
        (DEST/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/name,DEST/name)
    report=(ROOT/'handoff/report.md').read_text()
    report=report.replace('(../replay/report.md)','(replay/report.md)')
    for name in ('README.md','method.md','checkpoint-tables.md'):
        report=report.replace(']('+name+')','](handoff/'+name+')')
    (DEST/'report.md').write_text(report)
    print(f'{small} bytes in review. {len(review)} review files, {len(raw_files)} separate full ledgers, {len(list((DEST/"checkpoints/objects").glob("*.bin")))} unique local checkpoints.')

def archive(path, entries):
    records = []
    tmp=path.with_suffix('.building')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for name,p in sorted(entries.items()):
            z.write(p,name)
            records.append((name,sha(p)))
        z.writestr('SHA256SUMS', ''.join(f'{key}  {name}\n' for name,key in records))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {n for n,_ in records} | {'SHA256SUMS'}
        for name,key in records:
            if hashlib.sha256(z.read(name)).hexdigest()!=key:
                raise ValueError(name)
    tmp.replace(path)
    path.with_suffix('.zip.sha256').write_text(f'{sha(path)}  {path.name}\n')
    return path.stat().st_size

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('command', choices=('source','packet'))
    if ap.parse_args().command=='source':
        git_sources()
    else:
        publish()
