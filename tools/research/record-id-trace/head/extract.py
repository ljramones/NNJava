"""Export only the exact adapter rows used in the readout, plus original Bell replay references."""
import hashlib
import json
from pathlib import Path
import struct
HERE=Path(__file__).resolve().parent
RUNS=Path('/private/tmp/nnjava-step31/runs')
OLD=RUNS/'bell-cold'
OUT=HERE/'extracts'
def sha(content):return hashlib.sha256(content).hexdigest()
def records(path):return [json.loads(l) for l in path.read_text().splitlines()]
def save(name,value):
    (OUT/name).write_text(json.dumps(value,separators=(',',':'))+'\n')
def main():
    OUT.mkdir(exist_ok=True)
    historical=records(OLD/'margins.jsonl')
    free=[(r['id'],r['arm'],r['order'],r['step'],r['emitted_ids'][:3]) for r in records(OLD/'answers.jsonl') if r['id'].startswith('bell-') and r['arm']!='teacher']
    all_states=[dict(step=r['from'],**r) for r in records(RUNS/'bell-fit/steps.jsonl')]
    all_states.extend(r for r in records(RUNS/'bell-fit/diagnostics.jsonl') if r['step']==96)
    trajectory=[dict(arm=r['arm'],step=r['step'],a={k:r['a'][k] for k in ('first_margin','margin')},
                     b={k:r['b'][k] for k in ('first_margin','margin')}) for r in all_states if r['arm'].startswith('preference-')]
    save('references.json',dict(margins=historical,first_three_ids=free,
                                hashes=records(OLD/'tokenization.jsonl'),trajectory=trajectory))
    pinned=json.loads((OLD/'command.json').read_text())['checkpoint_sha256']
    index=[]
    for ln in (OLD/'heads.tsv').read_text().splitlines():
        arm,order,step,path=ln.split('\t')
        full=Path(path).read_bytes()
        assert sha(full)==pinned[path]
        n=8*4096*4
        def row(v):return full[20+n+32*v:20+n+32*(v+1)]
        geom=full[20:20+n]+row(1206)+row(1589)
        assert len(geom)==131136
        name=f'{arm}-{order}-{step}.rows'
        (OUT/name).write_bytes(geom)
        index.append(dict(arm=arm,order=order,step=int(step),source_sha256=sha(full),name=name,sha256=sha(geom)))
    save('rows.json',index)
if __name__=='__main__':main()
