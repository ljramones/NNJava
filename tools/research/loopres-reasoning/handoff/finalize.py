"""Finish scoring, branch commit and compact handoff when the single-lock run exits."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import subprocess
import sys
import time
import zipfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]
CHECKOUT=ROOT/'checkout'
OUT=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step37'
REF='refs/heads/research/step37-loopres'
BASE='129232a7cd3ef9ea6ba8ca6c5acbbd7d8022d137'
def run(args,cwd=ROOT,capture=False):
    return subprocess.run(list(map(str,args)),cwd=cwd,check=True,text=True,
                          stdout=subprocess.PIPE if capture else None).stdout
def py(program,*args):
    return run([sys.executable,'-B',program,*args])
def git(*args,capture=False):
    text=run(['git',*args],cwd=CHECKOUT,capture=capture)
    return text.strip() if capture else None
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def finish():
    for stage in ('qualify','evaluate'):
        assert json.loads((ROOT/f'control/{stage}-exit.json').read_text())['exit']==0
    py('handoff/reproduce.py')
    py('handoff/report.py')
    py('handoff/package.py','source')
    assert git('symbolic-ref','HEAD',capture=True)==REF
    head=git('rev-parse','HEAD',capture=True)
    if head==BASE:
        git('add','-f','--','tools/research/loopres-reasoning')
        git('diff','--cached','--check')
        git('commit','-qm','Compare LoopRes and Qwen reasoning under equal time')
        head=git('rev-parse','HEAD',capture=True)
    assert git('rev-parse','HEAD^',capture=True)==BASE and not git('status','--porcelain',capture=True)
    bundle=ROOT/'handoff/step37-research.bundle'
    git('bundle','create',bundle,REF,'^'+BASE)
    git('bundle','verify',bundle)
    meta={'branch':REF,'commit':head,'base':BASE,'bundle_sha256':sha(bundle),'bundle_bytes':bundle.stat().st_size}
    (ROOT/'handoff/revision.json').write_text(json.dumps(meta,indent=2)+'\n')
    py('handoff/package.py','packet')
    arc=OUT/'NNJava-Step37-review.zip'
    py('handoff/verify.py',arc)
    with tempfile.TemporaryDirectory(prefix='step37-offline-verify-') as tmp:
        with zipfile.ZipFile(arc) as z:
            z.extractall(tmp)
        run([sys.executable,'-B','handoff/reproduce.py'],cwd=tmp)
    print('Offline reproduction passed. Branch',head,'Archive',arc,arc.stat().st_size,'bytes.',flush=True)
if __name__=='__main__':
    if '--await' in sys.argv:
        while not (ROOT/'control/hardware-complete.json').is_file():
            time.sleep(10)
    finish()
