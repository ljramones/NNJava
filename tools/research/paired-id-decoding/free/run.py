"""Prepare the historical blinded prompts and run the free Bell decoder."""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import os
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
COLD = Path('/private/tmp/nnjava-step31/cold')
PRIOR = COLD.parent/'runs/bell-cold'
ORDER = ('teaching','clear1','clear1_rev','clear2','clear2_rev','no_list')
def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):
    return json.loads(path.read_text())
def bind():
    pin=read(COLD/'pinned-runtime.json')
    argv=read(PRIOR/'command.json')
    assert sha(PRIOR/'jobs.tsv')==argv['jobs_sha256']
    refs=read(COLD/'runtime.json')
    for p,h in refs['classes'].items():
        assert sha(COLD/'classes'/p)==h,p
    for p,h in pin['jars'].items():
        assert sha(p)==h,p
    return pin,argv
def prepare():
    pin,argv=bind()
    answers={}
    for line in (PRIOR/'jobs.tsv').read_text().splitlines():
        key,head,encoded=line.split('\t')
        if head=='parent/common/0' and key.startswith('bell-') and key[7:] in ORDER:
            answers[key]=encoded
    pairs=[]
    for w in ORDER:
        a,b=[answers['bell-'+s+'-'+w] for s in 'ab']
        assert base64.b64decode(a).replace(b'Document ID: X2489AC2',b'Document ID: X1A2779D')==base64.b64decode(b)
        pairs.append('\t'.join([w,a,b]))
    assert len(answers)==12
    (HERE/'prompts.tsv').write_text('\n'.join(pairs)+'\n')
    heads=[]
    for l in (PRIOR/'heads.tsv').read_text().splitlines():
        a,o,s,p=l.split('\t')
        if (a,o,s) in [('parent','common','0'),('kl','BA','96'),('preference','BA','96')]:
            digest=argv['checkpoint_sha256'][p]
            assert sha(p)==digest
            heads.append('\t'.join([a,digest,p]))
    assert len(heads)==3
    (HERE/'heads.tsv').write_text('\n'.join(heads)+'\n')
    classes=HERE/'classes';classes.mkdir(exist_ok=True)
    cp=os.pathsep.join([str(classes),str(COLD/'classes'),*pin['jars']])
    subprocess.run([str(Path(pin['java']).with_name('javac')),'--release','25','-cp',cp,'-d',classes,HERE/'Free33.java'],check=True)
    subprocess.run([pin['java'],'-cp',cp,'Free33','selftest'],check=True)
    inputs={str(p.relative_to(HERE)):sha(p) for p in [HERE/'run.py',HERE/'Free33.java',HERE/'heads.tsv',HERE/'prompts.tsv',*sorted(classes.glob('*.class'))]}
    (HERE/'pins.json').write_text(json.dumps(inputs,indent=2)+'\n')
def run():
    pin,_=bind()
    for p,h in read(HERE/'pins.json').items():
        assert sha(HERE/p)==h,p
    for l in (HERE/'heads.tsv').read_text().splitlines():
        _,h,p=l.split('\t');assert sha(p)==h,p
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    assert sha(pin['fixed_model'])==pin['checkpoint_sha256']
    out=HERE/'out';out.mkdir(exist_ok=False)
    cp=os.pathsep.join([str(HERE/'classes'),str(COLD/'classes'),*pin['jars']])
    subprocess.run([pin['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',cp,'Free33',
                    pin['fixed_model'],HERE/'heads.tsv',HERE/'prompts.tsv',out],check=True,pass_fds=(fd,))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('op',choices=('prepare','run'))
    (prepare if ap.parse_args().op=='prepare' else run)()
