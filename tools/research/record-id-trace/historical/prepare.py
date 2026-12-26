"""Construct historical readouts using exclusively the four previously opened Step 29 records."""
import hashlib
import json
import math
from pathlib import Path
import struct
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OLD = Path('/private/tmp/nnjava-step29')
STEP30 = Path('/private/tmp/nnjava-step30/data')
def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def save(path, obj):
    path.write_text(json.dumps(obj, indent=2)+'\n')
def chat(row):
    return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'
            'Follow the requested answer format. Give only the answer.'
            '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: '+
            row['case_id']+'\nReference: (none provided)\nQuestion: '+row['question']+
            '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
def main():
    prompts = rows(STEP30/'inputs.jsonl')
    keys = {r['id']:r for r in rows(STEP30/'keys.jsonl')}
    out = []
    for q in prompts:
        if q['template'] not in ('teach','original'): continue
        assert q['pair'] in ['p1','p2','p3','p4']
        out.append(dict(id=q['id'], pair=q['pair'], side=q['side'], template=q['template'],
                        case_id=q['case_id'], prompt=chat(q),
                        opening=keys[q['id']]['fields'][0]['answer'].capitalize()+' takes the'))
    assert len(out)==16
    (ROOT/'landmarks/previous.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out))
    result = []
    published = json.loads((OLD/'data/results/fixed/representation.json').read_text())['groups']
    for p in ['p1','p2','p3','p4']:
        folder=OLD/'runs'/f'{p}-fixed-cold'
        for d in ['features','forced-features']:
            meta = rows(folder/('answers.jsonl' if d=='features' else 'forced-features.jsonl'))
            if d=='features': meta=[r for r in meta if r['schedule']=='start']
            want={r['id']:r['first_hidden_sha256' if d=='features' else 'hidden_sha256'] for r in meta}
            delta={}; hashes={}
            for view in ['teach','test']:
                vec=[]
                for side in ['a','b']:
                    name=f'{p}-{side}-{view}'
                    raw=(folder/d/(name+'.f32')).read_bytes()
                    hashes[name]=hashlib.sha256(raw).hexdigest()
                    assert hashes[name]==want[name]
                    vec.append(struct.unpack('<4096f',raw))
                delta[view]=[a-b for a,b in zip(*vec)]
            a=delta['teach']; b=delta['test']
            cosine=math.fsum(x*y for x,y in zip(a,b))/(math.hypot(*a)*math.hypot(*b))
            assert math.isclose(cosine,published[d]['per_document'][p]['cosine'],abs_tol=1e-12)
            result.append(dict(document=p,landmark=d,cosine=cosine,vector_hashes=hashes))
    save(ROOT/'historical/prior-state-check.json',result)
if __name__=='__main__':main()
