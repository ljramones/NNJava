"""Build the installed llama.cpp reference and freeze extra context with its vocabulary-only CPU tokenizer."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

here=Path(__file__).resolve().parent
step=here.parent/'step10'
p=argparse.ArgumentParser();p.add_argument('gpu',type=Path);p.add_argument('checkpoint',type=Path);p.add_argument('build',type=Path)
a=p.parse_args();a.build.mkdir(exist_ok=True,parents=True)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compile(src,target):
    subprocess.run(['clang++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-I/opt/homebrew/include','-L/opt/homebrew/lib','-Wl,-rpath,/opt/homebrew/lib',src,'-lllama','-lggml','-lggml-base','-o',target],check=True)
compile(step/'reference/capture.cpp',a.build/'context-native')
source=(step/'reference/tokenize.cpp').read_text().replace('prompt_size = 4096, decode_steps = 128','prompt_size = 28672, decode_steps = 1')
(a.build/'extra.cpp').write_text(source)
compile(a.build/'extra.cpp',a.build/'extra-tokenize')
doc_names=['docs/primitives.md','docs/compute-runtime.md','docs/roadmap.md']
combined=b'\n\n'.join((a.gpu/x).read_bytes() for x in doc_names)
(a.build/'extra.txt').write_bytes(combined)
with (a.build/'tokenize.log').open('w') as log:subprocess.run([a.build/'extra-tokenize',a.checkpoint,a.build/'extra.txt',a.build/'extra.csv'],check=True,stderr=log)
orig=step/'reference/frozen/tokens.csv'
def read(path):
    with path.open() as f:return [int(r['input_token']) for r in csv.DictReader(f)]
short=read(orig);more=read(a.build/'extra.csv')
assert len(short)==4224 and len(more)==28673 and short[0]==more[0]==128000
long=more+short[1:]
assert len(long)==32896 and long[-4223:]==short[1:] and long.count(128000)==1
ids=here/'tokens-32768.csv'
with ids.open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['position','input_token']);w.writerows(enumerate(long))
(here/'fixtures.json').write_text(json.dumps({'short_sha256':sha(orig),'long_sha256':sha(ids),'extra_source_sha256':{x:sha(a.gpu/x) for x in doc_names},'stack':'1 BOS + 28672 extra document IDs + 4223 existing IDs'},indent=2)+'\n')
