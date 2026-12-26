"""Publish a compact audit ZIP and copy review documents to the local NNJava experiment branch."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
DEST=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step33'
STUDY=ROOT/'checkout/tools/research/paired-id-decoding'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def members():
    for top in ('control','audit','fork','free','score','handoff'):
        for p in sorted((ROOT/top).rglob('*')):
            rel=p.relative_to(ROOT)
            if p.is_file() and not p.is_symlink() and not any(x.startswith('.') or x in ('__pycache__','scratch') for x in rel.parts):
                if p.suffix not in ('.bin','.jar','.pyc','.pending','.gguf'):
                    yield p,rel
def source():
    for p,rel in members():
        if p.suffix in ('.class','.bundle','.log') or p.name=='revision.json':continue
        dst=STUDY/rel;dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,dst)
    (STUDY/'.gitattributes').write_text('*.csv -text whitespace=cr-at-eol,-blank-at-eol\n')
def packet():
    DEST.mkdir(exist_ok=True,parents=True)
    zipfile=DEST/'NNJava-Step33-review.zip'
    pending=zipfile.with_suffix('.pending');digests={}
    with ZipFile(pending,'w',ZIP_DEFLATED,compresslevel=8) as archive:
        for p,rel in members():
            key=rel.as_posix();digests[key]=sha(p);archive.write(p,key)
        archive.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sorted(digests.items())))
    with ZipFile(pending) as archive:
        assert set(archive.namelist())==set(digests)|{'SHA256SUMS'} and len(archive.namelist())==len(digests)+1
        assert all(hashlib.sha256(archive.read(n)).hexdigest()==v for n,v in digests.items())
    assert pending.stat().st_size<4_000_000
    pending.replace(zipfile)
    zipfile.with_suffix('.zip.sha256').write_text(sha(zipfile)+'  '+zipfile.name+'\n')
    report=(ROOT/'handoff/report.md').read_text()
    for path in re.findall(r'\]\(\.\./([^)]+)\)',report):
        dst=DEST/path;dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(ROOT/path,dst)
    (DEST/'report.md').write_text(report.replace('](../',']('))
    print(f'{len(digests)} checked files; {zipfile.stat().st_size:,} bytes.')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['source','packet'])
    (source if parser.parse_args().mode=='source' else packet)()
