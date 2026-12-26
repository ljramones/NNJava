import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRE=Path('/private/tmp/nnjava-step33')
COLD=Path('/private/tmp/nnjava-step31/cold')
PIN=json.loads((ROOT/'control/runtime.json').read_text())
BUNDLE=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step33/NNJava-Step33-review.zip'
CP=os.pathsep.join(map(str,[HERE/'classes',PRE/'free/classes',COLD/'classes',*PIN['jars']]))
WORDS=('teaching','clear1','clear1_rev')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(s):return [json.loads(l) for l in s.splitlines()]
def save(p,value):p.write_text(json.dumps(value,indent=2)+'\n')
def main(stage):
    if stage=='prepare':
        (HERE/'classes').mkdir(exist_ok=True)
        subprocess.run([str(Path(PIN['java']).with_name('javac')),'-cp',CP,'-d',str(HERE/'classes'),str(HERE/'BellReplay.java')],check=True)
        with zipfile.ZipFile(BUNDLE) as z:
            manifest={k:h for h,k in [l.split('  ',1) for l in z.read('SHA256SUMS').decode().splitlines()]}
            def read(k):
                data=z.read(k);assert hashlib.sha256(data).hexdigest()==manifest[k];return data.decode()
            keep=lambda r:r['head']=='preference' and r['mode']=='paired' and r['wording'] in WORDS
            ans=[r for r in rows(read('free/out/answers.jsonl')) if keep(r)]
            pos=[r for r in rows(read('free/out/positions.jsonl')) if keep(r)]
            assert len(ans)==6
            for r in ans:r.pop('elapsed_ns')
            save(HERE/'reference.json',dict(answers=ans,positions=pos))
            for f in ('prompts','heads'):
                txt=read('free/'+f+'.tsv')
                selected=[l for l in txt.splitlines() if l.split('\t')[0] in (WORDS if f=='prompts' else ('preference',))]
                (HERE/(f+'.tsv')).write_text('\n'.join(selected)+'\n')
            inherited={str(PRE/k):h for k,h in manifest.items() if k.startswith('free/classes/') and k.endswith('.class')}
            inherited.update({str(COLD/'classes'/k):h for k,h in json.loads((COLD/'runtime.json').read_text())['classes'].items()})
            save(HERE/'pins.json', dict(inherited=inherited,step33_archive_sha256=sha(BUNDLE)))
        return
    if stage=='run':
        fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
        assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
        _,h,path=(HERE/'heads.tsv').read_text().strip().split('\t')
        pins=json.loads((HERE/'pins.json').read_text())
        for k,want in {**pins['inherited'],**PIN['jars'],path:h,PIN['fixed_model']:PIN['checkpoint_sha256']}.items():assert sha(Path(k))==want,k
        out=HERE/'out';out.mkdir()
        subprocess.run([PIN['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',CP,'BellReplay',PIN['fixed_model'],HERE/'heads.tsv',HERE/'prompts.tsv',out],pass_fds=(fd,),check=True)
    ref=json.loads((HERE/'reference.json').read_text())
    for name in ['answers','positions']:
        data=rows((HERE/'out'/(name+'.jsonl')).read_text())
        if name=='answers':
            for r in data:r.pop('elapsed_ns')
        assert data==ref[name],name
    save(HERE/'out/checks.json',dict(responses=len(ref['answers']),full_vocabulary_positions=len(ref['positions']),
        teaching=['Ada takes the clapper.','Ada takes cradle.'],clear1=['Ada takes the clapper.','Ada takes the cradle.'],
        clear1_rev=['Vera takes the cradle.','Vera takes the cradle.'],triplet_reproduced=True))
if __name__=='__main__':main(sys.argv[1])
