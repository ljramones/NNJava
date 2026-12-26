"""Create a compact local Step 30 review pack containing the exact evidence and source."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DEST=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step30'
REPO=ROOT/'checkout/tools/research/record-wording'
PARTS=('data','score','model','control','audit','runs','handoff')
def entries():
    for part in PARTS:
        for p in sorted((ROOT/part).rglob('*')):
            if not p.is_file() or p.is_symlink() or any(v in p.parts for v in ('__pycache__','classes','.git')): continue
            if p.name.startswith('.') or p.suffix in ('.pyc','.class','.jar','.bin','.gguf') or p.name.endswith('.pending'):continue
            yield p
def source():
    REPO.mkdir(parents=True,exist_ok=True)
    (REPO/'.gitattributes').write_text('score/results/cells.csv -text whitespace=cr-at-eol\nhandoff/pair-answers.csv -text whitespace=-blank-at-eol\n')
    for p in entries():
        rel=p.relative_to(ROOT)
        if rel.parts[0]=='runs' and p.name not in ('answers.jsonl','complete.json','work.json'):continue
        if rel.parts[0]=='model' and p.suffix not in ('.py','.java','.md','.json'):continue
        if rel.parts[0]=='handoff' and p.suffix not in ('.md','.py','.csv'):continue
        dest=REPO/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(p,dest)
def publish():
    DEST.mkdir(exist_ok=True,parents=True)
    final=DEST/'NNJava-Step30-review.zip'
    tmp=final.with_suffix('.building')
    hashes={}
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for p in entries():
            rel=p.relative_to(ROOT).as_posix()
            data=p.read_bytes()
            hashes[rel]=hashlib.sha256(data).hexdigest()
            z.writestr(rel,data)
        z.writestr('SHA256SUMS',''.join(f'{h}  {f}\n' for f,h in sorted(hashes.items())))
    if tmp.stat().st_size>=4000000:raise ValueError('Review exceeds 4 MB')
    with zipfile.ZipFile(tmp) as z:
        assert set(z.namelist())==set(hashes)|{'SHA256SUMS'} and z.testzip() is None
        for name,h in hashes.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    tmp.replace(final)
    final.with_suffix('.zip.sha256').write_text(hashlib.sha256(final.read_bytes()).hexdigest()+'  '+final.name+'\n')
    for name in ('report.md','pair-answers.csv'):
        shutil.copyfile(ROOT/'handoff'/name,DEST/name)
    print(f'{final.stat().st_size:,} bytes; {len(hashes)} verified members')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['source','packet']);a=ap.parse_args()
    (source if a.action=='source' else publish)()
