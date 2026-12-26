"""Bundle study materials; keep model factors locally addressable by their SHA-256."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DEST=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step31'
STUDY=ROOT/'checkout/tools/research/object-preference'
PARTS=('control','data','score','fit','cold','runs','audit','handoff')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def entries():
    for top in PARTS:
        for p in sorted((ROOT/top).rglob('*')):
            parts=p.relative_to(ROOT).parts
            if not p.is_file() or p.is_symlink() or any(k.startswith('.') or k in ('__pycache__','classes','invalid','scratch') for k in parts):continue
            if p.suffix in ('.class','.pyc','.jar','.gguf') or p.name.endswith('-ready'):continue
            yield p
def source():
    STUDY.mkdir(exist_ok=True,parents=True)
    for p in entries():
        rel=p.relative_to(ROOT)
        if p.suffix in ('.bin','.bundle','.f32','.log','.npz','.gz'):continue
        if rel.parts[0]=='runs' and p.name not in ('gate.json','work.json','complete.json','budget.json','native-receipt.json'):continue
        if p.stat().st_size>400000:continue
        dest=STUDY/rel;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,dest)
    # Training and score evidence may contain quoted response text or CRLF encoded by the CSV writer.
    (STUDY/'.gitattributes').write_text('*.csv -text whitespace=cr-at-eol,-blank-at-eol\n')
def archive(path,files):
    tmp=path.with_suffix('.building');ids={}
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for name,p in sorted(files.items()):
            ids[name]=sha(p);z.write(p,name)
        z.writestr('SHA256SUMS',''.join(f'{h}  {k}\n' for k,h in sorted(ids.items())))
    with zipfile.ZipFile(tmp) as z:
        assert set(z.namelist())==set(ids)|{'SHA256SUMS'} and z.testzip() is None
        for name,h in ids.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    tmp.replace(path);path.with_suffix('.zip.sha256').write_text(sha(path)+'  '+path.name+'\n')
    return path.stat().st_size
def publish():
    DEST.mkdir(exist_ok=True,parents=True)
    raw={};review={};index={}
    for p in entries():
        name=p.relative_to(ROOT).as_posix();h=sha(p);n=p.stat().st_size
        if p.suffix=='.bin':
            loc=f'checkpoints/objects/{h}.bin';dst=DEST/loc;dst.parent.mkdir(exist_ok=True,parents=True)
            if not dst.exists():
                try:os.link(p,dst)
                except OSError:shutil.copyfile(p,dst)
            assert sha(dst)==h
        elif p.suffix in ('.f32','.npz') or (name.startswith('runs/') and n>550000 and p.name not in ('answers.jsonl','forced.jsonl')):
            loc='supplement';raw[name]=p
        else:
            loc='review';review[name]=p
        index[name]=dict(size=n,sha256=h,location=loc)
    def pack():
        fp=DEST/'files.json';fp.write_text(json.dumps(index,indent=2,sort_keys=True)+'\n')
        return archive(DEST/'NNJava-Step31-review.zip',{**review,'files.json':fp})
    size=pack()
    if size>3800000:
        extras=sorted([k for k in review if k.startswith('runs/') and review[k].name in ('positions.jsonl','states.jsonl','terms.jsonl','steps.jsonl','jobs.tsv')],key=lambda k:review[k].stat().st_size,reverse=True)
        for k in extras:
            raw[k]=review.pop(k);index[k]['location']='supplement'
        size=pack()
    if size>=4000000:raise ValueError(f'Need smaller review: {size}')
    if raw:archive(DEST/'NNJava-Step31-local-evidence.zip',raw)
    for n in ('report.md','pair-answers.csv','costs.csv'):
        p=ROOT/'handoff'/n
        if p.exists():shutil.copyfile(p,DEST/n)
    print(size,'review bytes;',len(review)+1,'review entries;',len(raw),'supplement entries.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd',choices=('source','packet'));a=ap.parse_args()
    (source if a.cmd=='source' else publish)()
