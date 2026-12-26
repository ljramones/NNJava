"""Make a compact web-review packet and a separate local residual-vector archive."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEST = Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step32'
SOURCE = ROOT/'checkout/tools/research/record-id-trace'
FOLDERS = ('analysis','control','head','historical','landmarks','replay','handoff')
def hashed(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def files():
    for name in FOLDERS:
        for p in sorted((ROOT/name).rglob('*')):
            rel=p.relative_to(ROOT)
            if any(x.startswith('.') or x in ('classes','__pycache__','build','scratch') for x in rel.parts):
                continue
            if not p.is_file() or p.name=='finished-queue' or p.suffix in ('.class','.pyc'):
                continue
            if rel.parts[:3]==('landmarks','out','states'):
                group='residuals'
            else:
                group='review'
            yield p,rel,group
def source():
    for p,rel,group in files():
        if group!='review' or p.suffix in ('.f32','.f16','.bin','.gz','.bundle','.log','.rows') or p.name=='revision.json':
            continue
        if rel.parts[:2] in [('replay','native'),('head','out')] and p.suffix=='.jsonl':
            continue
        if p.stat().st_size>550_000:
            continue
        dst=SOURCE/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    (SOURCE/'.gitattributes').write_text('*.csv -text whitespace=cr-at-eol,-blank-at-eol\n')
def archive(output, members):
    sums={}
    temporary=output.with_suffix('.pending')
    with ZipFile(temporary,'w',ZIP_DEFLATED,compresslevel=7) as z:
        for key,path in sorted(members.items()):
            sums[key]=hashed(path);z.write(path,key)
        z.writestr('SHA256SUMS',''.join(f'{h}  {k}\n' for k,h in sums.items()))
    with ZipFile(temporary) as z:
        assert len(z.namelist())==len(sums)+1
        for k,v in sums.items():
            assert hashlib.sha256(z.read(k)).hexdigest()==v,k
    temporary.replace(output)
    output.with_suffix('.zip.sha256').write_text(hashed(output)+'  '+output.name+'\n')
    print(f'{output.name}  {output.stat().st_size:,} bytes  {len(sums)} checksummed files')
def packet():
    DEST.mkdir(exist_ok=True,parents=True)
    groups={'review':{},'residuals':{}};inventory={}
    for p,rel,group in files():
        name=rel.as_posix();groups[group][name]=p
        inventory[name]=dict(group=group,sha256=hashed(p),bytes=p.stat().st_size)
    listing=DEST/'inventory.json';listing.write_text(json.dumps(inventory,indent=1,sort_keys=True)+'\n')
    groups['review']['inventory.json']=listing
    for group, members in groups.items():
        archive(DEST/f'NNJava-Step32-{group}.zip',members)
    assert (DEST/'NNJava-Step32-review.zip').stat().st_size<4_000_000
    report=(ROOT/'handoff/report.md').read_text()
    for name in re.findall(r'\]\(\.\./([^)]+)\)', report):
        target=DEST/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    (DEST/'report.md').write_text(report.replace('](../',']('))
    for path in ('replay/cold-answers.csv','replay/first-divergence.csv','analysis/shared-offset.csv'):
        p=ROOT/path
        if p.is_file():shutil.copyfile(p,DEST/p.name)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['source','packet'])
    arg=parser.parse_args()
    (packet if arg.action=='packet' else source)()
