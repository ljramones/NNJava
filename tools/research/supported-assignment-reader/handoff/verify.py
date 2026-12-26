"""Verify the compact Step 36 packet and reproduce its scored decision without opening the model."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(p.read_text())

def verify(packet):
    with TemporaryDirectory() as work, ZipFile(packet) as z:
        root=Path(work)
        manifest={n:h for h,n in (line.split('  ',1) for line in z.read('SHA256SUMS').decode().splitlines())}
        assert len(z.infolist())==len(manifest)+1 and set(z.namelist())==set(manifest)|{'SHA256SUMS'}
        for name,h in manifest.items():
            rel=Path(name)
            assert not rel.is_absolute() and '..' not in rel.parts
            p=root/rel;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(z.read(name))
            assert sha(p)==h,name
        def run(*args):
            subprocess.run([sys.executable,'-B',*args],cwd=root,stdout=subprocess.DEVNULL,check=True)
        run('control/lockrun.py','verify')
        receipts=[json.loads(l) for l in (root/'runs/stages.jsonl').read_text().splitlines()]
        assert len(receipts)==2 and [r['stage'] for r in receipts]==['initial','reopened']
        assert len({r['pid'] for r in receipts})==2 and receipts[0]['ended_utc']<=receipts[1]['started_utc']
        for r in receipts:
            loc=root/'runs'/r['stage']
            assert read(loc/'receipt.json')==r and r['exit']==0
            for k,h in r['files'].items():
                assert sha(loc/k)==h, k
        assert read(root/'runs/complete.json')['sha256']==sha(root/'runs/stages.jsonl')
        run('control/catalog.py')
        run('audit/verify_run.py')
        for args in read(root/'handoff/offline-commands.json'):
            run(*args)
        for k,h in manifest.items():
            if k.startswith(('audit/','score/')):
                assert sha(root/k)==h, k
        freeze=read(root/'control/freeze.json');exit_info=read(root/'control/native-exit.json')
        assert exit_info['exit']==0 and freeze['at']<=exit_info['started']
        print(f'Verified {len(manifest)} members and {len(freeze["files"])} frozen study files. Reproduced exact prompts, archive replay, paired cost, blind grading and gate.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('packet',type=Path);verify(ap.parse_args().packet)
