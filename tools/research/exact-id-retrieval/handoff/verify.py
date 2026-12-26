"""Recompute a Step 35 packet's routing, historical replay, timing and factual scores using only Python."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_text())

def verify(path):
    with tempfile.TemporaryDirectory() as folder, ZipFile(path) as z:
        root=Path(folder)
        manifest={name:h for h,name in (s.split('  ',1) for s in z.read('SHA256SUMS').decode().splitlines())}
        assert len(manifest)+1==len(z.infolist()) and set(manifest)|{'SHA256SUMS'}==set(z.namelist())
        for name,expected in manifest.items():
            rel=Path(name)
            assert not rel.is_absolute() and '..' not in rel.parts
            dst=root/rel;dst.parent.mkdir(exist_ok=True,parents=True);dst.write_bytes(z.read(name))
            assert sha(dst)==expected,name
        def run(*args):
            subprocess.run([sys.executable,'-B',*args],cwd=root,check=True,stdout=subprocess.DEVNULL)
        run('control/lockrun.py','verify')
        run('audit/inputs.py')
        for r in [json.loads(x) for x in (root/'runs/stages.jsonl').read_text().splitlines()]:
            assert r['exit']==0 and read(root/'runs'/r['stage']/'receipt.json')==r
            for k,h in r['files'].items():
                assert sha(root/'runs'/r['stage']/k)==h
        assert read(root/'control/native-exit.json')['exit']==0
        assert read(root/'control/freeze.json')['at']<=read(root/'control/native-exit.json')['started']
        assert read(root/'runs/complete.json')['hash']==sha(root/'runs/stages.jsonl')
        run('audit/readout.py')
        run('app/inspect_store.py','runs/record-store','data/direct-v2.tsv','--out','audit/final-store.json')
        for args in read(root/'handoff/offline-commands.json'):
            run(*args)
        for name,digest in manifest.items():
            if name.startswith(('score/','audit/')):
                assert sha(root/name)==digest,name
        print(f'Verified {len(manifest)} entries. Recomputed original source-token replay, known and absent routing, durable record contents, paired latency, and strict scores.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('zip',type=Path);verify(p.parse_args().zip)
