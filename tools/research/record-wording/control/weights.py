"""Verify the Step 29 release packet and the exact serialized factors used at inference."""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step29'
REVIEW_SHA='a9429a361ff784d705efdaeab61cd7bf87a69941153f9d2fe11dddfdf6cc5e88'
BASE='cfd8829a7c7ff2e59127541cfc031f48f115f72a'
SCHEDULES=('alternating-AB','alternating-BA','joint-AB','joint-BA')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()
def collect(directory):
    src=directory/'NNJava-Step29-review.zip'
    assert sha(src)==REVIEW_SHA, 'Review archive differs from original Step 29 checksum'
    pairs={}
    with zipfile.ZipFile(src) as z:
        assert json.loads(z.read('handoff/revision.json'))['commit']==BASE
        idx=json.loads(z.read('files.json'))
        for pair in ('p1','p2','p3','p4'):
            prefix=f'runs/{pair}-fixed/'
            meta=json.loads(z.read(prefix+'complete.json'))['snapshots']
            pairs[pair]={}
            for arm in ('parent',*SCHEDULES):
                name='alternating-AB/start.bin' if arm=='parent' else arm+'/adapter.bin'
                v=idx[prefix+name]
                p=directory/v['location']
                assert p.is_file() and p.stat().st_size==v['bytes']==4235284
                with p.open('rb') as f:
                    m,w,n,r,k=struct.unpack('>5I',f.read(20))
                assert (m,w,n,r,k)==(0x53323741,4096,128256,8,0 if arm=='parent' else 96)
                assert sha(p)==v['sha256']==meta[name]
                pairs[pair][arm]=dict(path=str(p.resolve()),sha256=meta[name],updates=k)
    ids={r['sha256'] for g in pairs.values() for r in g.values()}
    assert len(ids)==17 and len({v['parent']['sha256'] for v in pairs.values()})==1
    return dict(step29_commit=BASE,review_sha256=REVIEW_SHA,unique_objects=len(ids),pairs=pairs)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--previous',type=Path,default=DEFAULT)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    data=collect(args.previous)
    dest=ROOT/'control/checkpoints.json'
    if args.write:
        dest.write_text(json.dumps(data,indent=2)+'\n')
    else:
        assert data==json.loads(dest.read_text()), 'Checkpoints changed'
    print('Verified 16 trained checkpoints and one shared parent against the Step 29 packet.')
