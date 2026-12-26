"""Render both prompts from the commission and source records, independent of the native reader."""
from base64 import b64decode,b64encode
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
def getrows(p):return [s.split('\t') for s in p.read_text().splitlines()]
def dec(t):return b64decode(t,validate=True).decode('utf-8')
def encoded(x):return b64encode(x.encode()).decode('ascii')
def documents(path):
    return {rid:(int(rev),dec(s)) for rid,rev,s in getrows(path)}
def prompts():
    proposed=next(l.removeprefix('> ') for l in (ROOT/'control/commission.md').read_text().splitlines() if l.startswith('> '))
    one='Follow the requested answer format. Give only the answer.'
    v1=documents(ROOT/'data/ingest.tsv')
    v2=v1|documents(ROOT/'data/update.tsv')
    out=[]
    for key,phase,rid,question in getrows(ROOT/'data/jobs.tsv'):
        assert phase in ('v1','live','reopened')
        rev,src=(v1 if phase=='v1' else v2)[rid]
        q=dec(question)
        user='<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: '+rid+'\nReference: '+src+'\nQuestion: '+q+'<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
        for arm,system in [('baseline',one),('candidate',one+' '+proposed)]:
            full='<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'+system+user
            out.append(dict(case_key=key,arm=arm,stage=phase,record_id=rid,revision=rev,source_sha256=hashlib.sha256(src.encode()).hexdigest(),question=q,prompt=full))
    assert len(out)==544
    return out
def main(record):
    d=ROOT/'control'
    catalog=prompts()
    out=d/'prompt-catalog.jsonl'
    if record:
        runtime=json.loads((d/'runtime.json').read_text());cp=os.pathsep.join(runtime['jars'])
        with tempfile.TemporaryDirectory() as t:
            temp=Path(t);input_path=temp/'rendered.tsv';output_path=temp/'tokenized.tsv'
            input_path.write_text(''.join(f"{r['case_key']}\t{r['arm']}\t{encoded(r['prompt'])}\n" for r in catalog))
            subprocess.run([str(Path(runtime['java']).with_name('javac')),'--release','25','-cp',cp,'-d',str(temp),str(d/'TokenCatalog.java')],check=True)
            subprocess.run([runtime['java'],'-cp',str(temp)+os.pathsep+cp,'TokenCatalog',runtime['fixed_model'],str(input_path),str(output_path)],check=True)
            for r,(key,arm,ids) in zip(catalog,getrows(output_path),strict=True):
                assert (r['case_key'],r['arm'])==(key,arm)
                r['prompt_ids']=json.loads(ids)
            out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in catalog))
    else:
        for r,line in zip(catalog,out.read_text().splitlines(),strict=True):
            row=json.loads(line);assert row.pop('prompt_ids') and r==row
    print(len(catalog),'independently rendered case/arm prompts')
if __name__=='__main__':main('--record' in sys.argv)
