"""Import Bell-only references from verified Step 31/32 ZIP members."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
HERE = Path(__file__).resolve().parent
TARGET = Path.home() / "Dynamis/Layer1-Foundation/vectrix/target"

def sha(b):
    return hashlib.sha256(b).hexdigest()

def reads(z, name, manifest):
    data = z.read(name)
    assert sha(data) == manifest[name], name
    return data

def extract(step, names):
    path = TARGET / f'NNJava-Step{step}/NNJava-Step{step}-review.zip'
    with ZipFile(path) as z:
        manifest = dict((name,h) for h,name in [s.split('  ',1) for s in z.read('SHA256SUMS').decode().splitlines()])
        return {n:reads(z,n,manifest) for n in names}, dict(archive_sha256=sha(path.read_bytes()),members={n:manifest[n] for n in names})

def main():
    src31, meta31 = extract(31, ['score/grade.py','score/no_list.py','score/results-bell/manual-annotations.jsonl','data/bell/eval-keys.jsonl'])
    for f in ['grade.py','no_list.py']:
        (HERE / f).write_bytes(src31['score/'+f])
    (HERE/'historical-labels.jsonl').write_bytes(src31['score/results-bell/manual-annotations.jsonl'])
    keys=[json.loads(l) for l in src31['data/bell/eval-keys.jsonl'].splitlines()]
    (HERE/'keys.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in keys if x['format']=='two'))
    src32,meta32 = extract(32,['replay/native/answers.jsonl','replay/native/positions.jsonl','replay/cold-answers.csv'])
    keep=lambda r: r['id'].startswith(('bell-a-','bell-b-')) and (r['arm'],r['order'],r['step']) in [('parent','common',0),('preference','BA',96),('kl','BA',96)]
    import csv
    old_labels={ (r['arm'],r['template'],r['side']):r for r in csv.DictReader(io.StringIO(src32['replay/cold-answers.csv'].decode())) if (r['arm'],r['order'],int(r['step'])) in [('parent','common',0),('preference','BA',96),('kl','BA',96)]}
    out={}
    for name in ['answers','positions']:
        rs=[r for r in map(json.loads,src32['replay/native/'+name+'.jsonl'].splitlines()) if keep(r)]
        for r in rs:
            if 'elapsed_ns' in r:del r['elapsed_ns']
            if name=='answers':
                _,side,template=r['id'].split('-',2)
                r['prior_qualified_score']=old_labels[(r['arm'],template,side)]['assignment_correct']=='True'
        out[name]=rs
    assert len(out['answers'])==36
    (HERE/'reference.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    (HERE/'reference-sources.json').write_text(json.dumps({'step31':meta31,'step32':meta32},indent=2)+'\n')
if __name__=='__main__':main()
