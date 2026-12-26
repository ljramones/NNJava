"""Restore each checkpoint to a disposable evidence tree from the separate verified weight archive."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile
def sha(b):return hashlib.sha256(b).hexdigest()
def run(evidence,archive):
    idx=json.loads((evidence/'checkpoints.json').read_text())
    assert sha(archive.read_bytes())==idx['archive']['sha256']
    with ZipFile(archive) as z:
        for rel,h in idx['paths'].items():
            out=(evidence/rel).resolve()
            assert out.is_relative_to(evidence.resolve()) and out.suffix=='.bin'
            blob=z.read('objects/'+h+'.bin')
            assert sha(blob)==h
            if out.is_file():
                assert sha(out.read_bytes())==h
            else:
                out.parent.mkdir(exist_ok=True,parents=True);out.write_bytes(blob)
    print('Verified and restored',len(idx['paths']),'named checkpoints.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);p.add_argument('archive',type=Path)
    a=p.parse_args();run(a.evidence,a.archive)
