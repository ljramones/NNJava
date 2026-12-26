"""Compile or run the read-only Bell trace using the pinned Step 31 classpath and artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
STEP31 = Path('/private/tmp/nnjava-step31')
COLD = STEP31/'runs/bell-cold'
SOURCE = STEP31/'cold'
ARGS = json.loads((COLD/'command.json').read_text())
CLASSES = HERE/'classes'
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def check(path,expected):
    if digest(Path(path))!=expected:
        raise ValueError(f'Pinned input changed: {path}')
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=['compile','run'])
    phase=cli.parse_args().phase
    java=Path(ARGS['argv'][0])
    cp=str(CLASSES)+':'+ARGS['argv'][4]
    pinned=json.loads((SOURCE/'runtime.json').read_text())
    for file,sha in pinned['jars'].items():check(file,sha)
    for file,sha in pinned['classes'].items():check(SOURCE/'classes'/file,sha)
    for file,sha in ARGS['checkpoint_sha256'].items():check(file,sha)
    check(COLD/'forced-jobs.tsv',ARGS['forced_jobs_sha256'])
    if phase=='compile':
        CLASSES.mkdir(exist_ok=True)
        subprocess.run([str(java.with_name('javac')),'-cp',cp,'-d',str(CLASSES),str(HERE/'HeadTrace32.java')],check=True)
        return
    out=HERE/'out'
    out.mkdir(exist_ok=True)
    command=[str(java),'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',cp,'HeadTrace32',ARGS['argv'][6],
             str(COLD/'heads.tsv'),str(COLD/'forced-jobs.tsv'),str(out)]
    subprocess.run(command,check=True)
if __name__=='__main__':main()
