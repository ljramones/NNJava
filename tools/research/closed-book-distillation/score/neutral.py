"""Neutral evaluation transport. Unblinding is separate and checks the extraction digest."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
from analysis import keytab,readlines,lines,save,grade,report,ARMS
CODES=('cold-a','cold-b','cold-c','cold-d')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def blind(sealed,ind,out):
    out.mkdir(exist_ok=True,parents=True)
    if (out/'blind-assertions-frozen.json').exists():raise FileExistsError('blind extraction already frozen')
    k=keytab(sealed)
    specs={i:dict(fields=[dict(type=f['type'],choices=sorted(f['choices'])) for f in r['fields']],category=r.get('category')) for i,r in k.items()}
    save(out/'parser-specs.json',specs)
    tags={};rows=[];source_digests={}
    for c in CODES:
        paths=[ind/(c+'.jsonl'),ind/c/'answers.jsonl']
        existing=[p for p in paths if p.is_file()]
        if len(existing)!=1:raise ValueError(f'{c}: expected one input under {ind}')
        p=existing[0];a=readlines(p);source_digests[c]=sha(p)
        assert len(a)==416 and len(a)==len(k) and {r['id'] for r in a}==set(k)
        for row in a:
            token=hashlib.sha256(('step27/neutral/1/'+c+'/'+row['id']).encode()).hexdigest()[:20]
            assert token not in tags
            tags[token]=c;rows.append(dict(token=token,id=row['id'],generated=row['generated']))
    lines(out/'blind-predictions.jsonl',sorted(rows,key=lambda x:x['token']))
    save(out/'opaque-codes.json',tags)
    grade(out)
    save(out/'blind-assertions-frozen.json',dict(utc=now(),scored=4*len(k),source_digests=source_digests,
        frozen={f:sha(out/f) for f in ('blind-predictions.jsonl','opaque-codes.json','parser-specs.json','blind-assertions.jsonl')}))
def reveal(sealed,out,identity,queries,qualification=None):
    freeze=json.loads((out/'blind-assertions-frozen.json').read_text())
    for f,h in freeze['frozen'].items():assert sha(out/f)==h
    by_code=json.loads(identity.read_text())
    assert set(by_code)==set(CODES) and set(by_code.values())==set(ARMS)
    tags=json.loads((out/'opaque-codes.json').read_text())
    save(out/'arm-key.json',{k:by_code[x] for k,x in tags.items()})
    report(sealed,out,queries,qualification)
    save(out/'unblinding-receipt.json',dict(utc=now(),arm_map_sha=sha(identity),blind_freeze_sha=sha(out/'blind-assertions-frozen.json'),decision_sha=sha(out/'decision.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser();ss=p.add_subparsers(dest='mode',required=True)
    x=ss.add_parser('blind');x.add_argument('sealed',type=Path);x.add_argument('ind',type=Path);x.add_argument('out',type=Path)
    x=ss.add_parser('reveal');x.add_argument('sealed',type=Path);x.add_argument('out',type=Path);x.add_argument('identity',type=Path);x.add_argument('queries',type=Path);x.add_argument('--qualification',type=Path)
    a=p.parse_args()
    if a.mode=='blind':blind(a.sealed,a.ind,a.out)
    if a.mode=='reveal':reveal(a.sealed,a.out,a.identity,a.queries,a.qualification)
