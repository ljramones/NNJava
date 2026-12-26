"""Validate the review index and rerun available offline numerical and behavioral checks."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import zipfile

def unpack(source, dest, index=None):
    with zipfile.ZipFile(source) as z:
        names=z.namelist()
        assert len(names)==len(set(names)) and set(names)>={'SHA256SUMS'}
        manifest={}
        for l in z.read('SHA256SUMS').decode().splitlines():
            match=re.fullmatch(r'([0-9a-f]{64})  (.+)',l)
            assert match,l
            h,name=match.groups()
            p=PurePosixPath(name)
            assert not p.is_absolute() and '..' not in p.parts and p.as_posix()==name and '\\' not in name and name not in manifest
            manifest[name]=h
        assert set(names)==set(manifest)|{'SHA256SUMS'}
        location='supplement' if index is not None else 'review'
        if index is None:
            index=json.loads(z.read('files.json'))
        expected={k for k,v in index.items() if v['location']==location}
        assert expected|({'files.json'} if location=='review' else set())==set(manifest)
        for name,h in manifest.items():
            blob=z.read(name)
            assert hashlib.sha256(blob).hexdigest()==h
            if name in index:assert index[name]['sha256']==h and index[name]['size']==len(blob)
            path=dest/name;path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:f.write(blob)
        print(f'{source.name}: verified {len(manifest)} files')
        return index
def run(root,*args):
    subprocess.run([sys.executable,'-B',*args],cwd=root,check=True,stdout=subprocess.DEVNULL)
def main():
    args=argparse.ArgumentParser()
    args.add_argument('review',type=Path);args.add_argument('--supplement',type=Path)
    a=args.parse_args()
    with tempfile.TemporaryDirectory(prefix='step31-audit-') as tmp:
        root=Path(tmp);idx=unpack(a.review,root)
        if a.supplement:unpack(a.supplement,root,idx)
        load=lambda n:json.loads((root/n).read_text())
        freeze=load('control/freeze31.json')
        for k,v in freeze['files'].items():assert idx[k]['sha256']==v
        checks=load('control/completed.json')
        g=load('runs/bell-fit/gate.json')
        ok=all(g['orders'][o][s]>0 for o in ['AB','BA'] for s in ['a','b'])
        assert ok==g['qualified']==checks['fresh_released']
        pairs=checks['hardware_pairs']
        assert pairs==(['bell']+[f'p{i}' for i in range(1,9)] if ok else ['bell'])
        jobs=load('control/jobs.json')
        assert len(jobs)==2*len(pairs) and all(row['exit']==0 for row in jobs) and all(a['ended']<=b['started'] for a,b in zip(jobs,jobs[1:]))
        for pair,items in load('control/snapshots-before-cold.json')['pairs'].items():
            for name,h in items.items():assert idx[f'runs/{pair}-fit/{name}']['sha256']==h
        before=(root/'audit/reference-gradient.json').read_bytes()
        run(root,'audit/gradient_reference.py')
        assert (root/'audit/reference-gradient.json').read_bytes()==before
        if (root/'audit/recompute.py').exists():run(root,'audit/recompute.py')
        print(f'Independently verified Bell gate, {len(pairs)} document(s), {len(jobs)} sequential jobs, checkpoint identities and numerical gradient.')
if __name__=='__main__':main()
