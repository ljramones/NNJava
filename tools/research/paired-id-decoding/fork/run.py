"""Compile and run the native Bell continuation stage using Step 31/32 frozen inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

HERE=Path(__file__).resolve().parent
OLD=Path('/private/tmp/nnjava-step31')
COLD=OLD/'runs/bell-cold'
RUNTIME=OLD/'cold'
Z=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step32/NNJava-Step32-review.zip'
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','run']);args=ap.parse_args()
    pin=json.loads((RUNTIME/'pinned-runtime.json').read_text())
    cold=json.loads((COLD/'command.json').read_text())
    runtime=json.loads((RUNTIME/'runtime.json').read_text())
    for name,h in runtime['classes'].items():assert sha(RUNTIME/'classes'/name)==h,name
    for name,h in pin['jars'].items():assert sha(Path(name))==h,name
    cp=os.pathsep.join([str(HERE/'classes'),str(RUNTIME/'classes'),*pin['jars']]);java=Path(pin['java'])
    if args.action=='prepare':
        (HERE/'classes').mkdir(exist_ok=True)
        subprocess.run([java.with_name('javac'),'--release','25','-cp',cp,'-d',HERE/'classes',HERE/'Forced33.java'],check=True)
        kept=[s for s in (COLD/'heads.tsv').read_text().splitlines() if s.startswith('parent\t') or '\tBA\t96\t' in s]
        assert len(kept)==3
        (HERE/'heads.tsv').write_text('\n'.join(kept)+'\n')
        assert sha(COLD/'forced-jobs.tsv')==cold['forced_jobs_sha256']
        (HERE/'jobs.tsv').write_bytes((COLD/'forced-jobs.tsv').read_bytes())
        with zipfile.ZipFile(Z) as archive:
            raw=archive.read('head/out/branches.jsonl')
            manifest=dict((n,h) for h,n in (s.split('  ',1) for s in archive.read('SHA256SUMS').decode().splitlines()))
            assert hashlib.sha256(raw).hexdigest()==manifest['head/out/branches.jsonl']
        ledger=[]
        for row in map(json.loads,raw.splitlines()):
            if row['arm']!='parent' and (row['order'],row['step'])!=('BA',96):continue
            key='/'.join(str(row[k]) for k in ['id','arm','object','index'])
            ledger.append([key,*[row[k] for k in ['logp','hidden_sha256','base_sha256','token','adapted','adapted_logZ']]])
        assert len(ledger)==216
        (HERE/'reference.tsv').write_text(''.join('\t'.join(map(str,row))+'\n' for row in ledger))
        paths=[Path(l.split('\t')[-1]) for l in kept]
        for p in paths:assert sha(p)==cold['checkpoint_sha256'][str(p)]
        (HERE/'pins.json').write_text(json.dumps(dict(source_archive=sha(Z),archived_branches=hashlib.sha256(raw).hexdigest(),
            checkpoint=pin['checkpoint_sha256'],heads={str(p):sha(p) for p in paths},local={n:sha(HERE/n) for n in ['jobs.tsv','heads.tsv','reference.tsv','Forced33.java','classes/Forced33.class']}),indent=2)+'\n')
        return
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    pins=json.loads((HERE/'pins.json').read_text())
    for name,h in pins['local'].items():assert sha(HERE/name)==h,name
    for p,h in pins['heads'].items():assert sha(Path(p))==h,p
    assert sha(Path(pin['fixed_model']))==pins['checkpoint']
    (HERE/'out').mkdir(exist_ok=True)
    subprocess.run([java,'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',cp,'Forced33',pin['fixed_model'],HERE/'heads.tsv',HERE/'jobs.tsv',HERE/'reference.tsv',HERE/'out'],check=True)
if __name__=='__main__':main()
