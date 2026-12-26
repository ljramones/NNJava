"""Build a compact, offline-scoreable LoopRes review and stage the research branch."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
OUT=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step37'
STUDY=ROOT/'checkout/tools/research/loopres-reasoning'
TOP=('audit','control','models','data','handoff','runner','runs','score')

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def members():
    for name in TOP:
        for p in sorted((ROOT/name).rglob('*')):
            rel=p.relative_to(ROOT)
            if not p.is_file() or p.is_symlink() or any(x.startswith('.') or x in ('__pycache__','venv') for x in rel.parts):
                continue
            if p.suffix in ('.bin','.safetensors','.gguf','.pt','.pth','.jar','.pending','.pyc','.bundle','.zip'):
                continue
            yield p,rel
def source():
    for p,rel in members():
        if p.name=='revision.json' or p.suffix=='.log':
            continue
        dest=STUDY/rel;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(p,dest)
    (STUDY/'.gitattributes').write_text('*.csv -text whitespace=cr-at-eol,-blank-at-eol\n*.tsv -text whitespace=cr-at-eol,-blank-at-eol\n*.jsonl -text\nmodels/upstream/** -text -whitespace\nmodels/reference/** -text -whitespace\n')
    shutil.copy2(ROOT/'handoff/README.md',STUDY/'README.md')
def packet():
    OUT.mkdir(exist_ok=True,parents=True)
    file=OUT/'NNJava-Step37-review.zip'; tmp=file.with_suffix('.pending');m={}
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=9) as z:
        for p,r in members():
            z.write(p,r.as_posix());m[r.as_posix()]=sha(p)
        z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sorted(m.items())))
    tmp.replace(file);file.with_suffix('.zip.sha256').write_text(sha(file)+'  '+file.name+'\n')
    report=(ROOT/'handoff/report.md').read_text()
    for rel in re.findall(r'\]\(\.\./([^)]+)\)',report):
        dest=OUT/rel;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(ROOT/rel,dest)
    (OUT/'report.md').write_text(report.replace('](../',']('))
    bundle=ROOT/'handoff/step37-research.bundle'
    shutil.copy2(bundle,OUT/bundle.name)
    print(json.dumps(dict(file=str(file),sha256=sha(file),entries=len(m),bytes=file.stat().st_size)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('source','packet'))
    {'source':source,'packet':packet}[parser.parse_args().phase]()
