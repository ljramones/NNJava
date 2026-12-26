"""Build a small portable audit ZIP and stage research sources within the local checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step36'
STUDY = ROOT/'checkout/tools/research/supported-assignment-reader'
TOP = ('app','audit','control','data','handoff','native','runs','score')

def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def members():
    for name in TOP:
        for p in sorted((ROOT/name).rglob('*')):
            rel = p.relative_to(ROOT)
            if not p.is_file() or p.is_symlink() or any(x.startswith('.') or x=='__pycache__' for x in rel.parts):
                continue
            if p.suffix in ('.bin','.gguf','.jar','.pyc','.pending','.zip','.bundle'):
                continue
            yield p, rel

def source():
    for p,rel in members():
        if p.name=='revision.json' or p.suffix in ('.class','.log','.record'):
            continue
        dst = STUDY/rel
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(p,dst)
    (STUDY/'.gitattributes').write_text('*.tsv -text whitespace=cr-at-eol,-blank-at-eol\n*.csv -text whitespace=cr-at-eol,-blank-at-eol\n*.jsonl -text\n')
    shutil.copy2(ROOT/'handoff/README.md',STUDY/'README.md')

def packet():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    archive=OUTPUT/'NNJava-Step36-review.zip'
    tmp=archive.with_suffix('.pending')
    result={}
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=8) as z:
        for p,rel in members():
            z.write(p,rel.as_posix());result[rel.as_posix()]=digest(p)
        z.writestr('SHA256SUMS',''.join(f'{h}  {k}\n' for k,h in sorted(result.items())))
    tmp.replace(archive)
    archive.with_suffix('.zip.sha256').write_text(digest(archive)+'  '+archive.name+'\n')
    report=(ROOT/'handoff/report.md').read_text()
    for rel in re.findall(r'\]\(\.\./([^)]+)\)',report):
        p=OUTPUT/rel;p.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(ROOT/rel,p)
    (OUTPUT/'report.md').write_text(report.replace('](../',']('))
    shutil.copy2(ROOT/'handoff/step36-research.bundle',OUTPUT/'step36-research.bundle')
    print(json.dumps(dict(members=len(result),bytes=archive.stat().st_size,file=str(archive),sha256=digest(archive))))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('source','packet'))
    {'source':source,'packet':packet}[parser.parse_args().phase]()
