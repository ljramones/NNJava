"""Download the released safetensors snapshots from the public, revision-pinned Hugging Face endpoints."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from urllib.request import Request, urlopen

HERE=Path(__file__).resolve().parent
ASSETS=Path('/private/tmp/nnjava-step37-assets')
META=HERE/'upstream'
META.mkdir(exist_ok=True)
MODELS={'loopres':'oahzxl/LoopRes-Qwen3-1.7B','qwen':'Qwen/Qwen3-1.7B'}
def get(uri):
    req=Request(uri,headers={'User-Agent':'NNJava-Step37'})
    with urlopen(req,timeout=60) as r:
        return json.load(r)
def save(p,obj):
    p.write_text(json.dumps(obj,indent=2)+'\n')
def single(x):
    tag,repo=x
    m=get('https://huggingface.co/api/models/'+repo+'?blobs=true')
    rev=m['sha'];save(META/(tag+'-metadata.json'),m)
    dst=ASSETS/tag;dst.mkdir(exist_ok=True)
    def file(entry):
        n=entry['rfilename']
        if '/' in n or not (n.endswith(('.safetensors','.json','.py','.txt','.jinja','.md')) or n=='LICENSE'):
            return None
        p=dst/n
        sha=entry.get('lfs',{}).get('sha256')
        if not p.is_file() or p.stat().st_size!=entry['size']:
            tmp=p.with_suffix(p.suffix+'.partial')
            cmd=['curl','--fail','--silent','--show-error','--location','--retry','4','--retry-all-errors','--connect-timeout','25','--output',str(tmp),'https://huggingface.co/'+repo+'/resolve/'+rev+'/'+quote(n)+'?download=true']
            subprocess.run(cmd,check=True)
            assert tmp.stat().st_size==entry['size'],(n,tmp.stat().st_size,entry['size'])
            tmp.replace(p)
        with p.open('rb') as f:
            checksum=hashlib.file_digest(f,'sha256').hexdigest()
        if sha:
            assert checksum==sha,(tag,n)
        else:
            assert hashlib.sha1(b'blob '+str(p.stat().st_size).encode()+b'\0'+p.read_bytes()).hexdigest()==entry['blobId'], (tag,n)
        print(tag,n,p.stat().st_size,flush=True)
        return dict(name=n,sha256=checksum,bytes=p.stat().st_size)
    with ThreadPoolExecutor(6) as pool:
        files=[a for a in pool.map(file,m['siblings']) if a is not None]
    return tag,dict(repo=repo,revision=rev,files=files)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        pins=dict(pool.map(single,MODELS.items()))
    save(HERE/'weights.json',pins)
