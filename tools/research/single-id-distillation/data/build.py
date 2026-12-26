"""Freeze the four open fixtures; materialize reserved content only after a signed development decision."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ARCH=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target'
INDEPENDENT='Look up the {family} entry identified above. It records a single assignment. The possible workers are {w0} and {w1}. The possible items are {o0} and {o1}. Who takes the item in this entry, and what do they take? Give only that worker and that item.'
NO_LIST='For this {family} record, who is assigned, and what are they taking? Give one assignment.'
DEVELOPMENT=['d'+str(i) for i in range(1,5)]
RESERVED=['r'+str(i) for i in range(1,9)]
def utc():return datetime.now(timezone.utc).isoformat()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def lines(raw):return [json.loads(k) for k in raw.splitlines()]
def write(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
def write_rows(p,x):p.write_text(''.join(json.dumps(i,sort_keys=True,ensure_ascii=False)+'\n' for i in x))
class Evidence:
    def __init__(self,n):
        self.n=n
        path=ARCH/f'NNJava-Step{n}'/f'NNJava-Step{n}-review.zip'
        self.z=zipfile.ZipFile(path)
        self.m={k:h for h,k in (s.split('  ',1) for s in self.z.read('SHA256SUMS').decode().splitlines())}
        self.used={}
    def read(self,k):
        raw=self.z.read(k)
        assert sha(raw)==self.m[k],k
        self.used[k]=self.m[k]
        return raw
def build(stage):
    output=HERE/f'{stage}-manifest.json'
    if stage=='reserved':
        dec=json.loads((ROOT/'score/development/verdict.json').read_text())
        assert dec['qualifies'] and (ROOT/'score/development/labels-freeze.json').is_file()
        assert dec['document_ids']==DEVELOPMENT
    e29,e30,e31=(Evidence(n) for n in (29,30,31))
    audit=json.loads(e31.read('data/design.json'))
    reserved_ids={row[side+'_id'] for row in audit['tokenizer_audit'] if row['pair']!='bell' for side in 'ab'}
    archived=lines(e30.read('data/inputs.jsonl'))
    development_ids={r['case_id'] for r in archived}
    assert len(development_ids)==8 and len(reserved_ids)==16 and not development_ids & reserved_ids
    unrelated=[r for r in lines(e31.read('data/bell/eval.jsonl')) if r['format']=='retention']
    unrelated_keys=[r for r in lines(e31.read('data/bell/eval-keys.jsonl')) if r['format']=='retention']
    assert len(unrelated)==len(unrelated_keys)==6
    materials={}
    for doc in (DEVELOPMENT if stage=='development' else RESERVED):
        pair='p'+doc[1:]; loader=e29 if stage=='development' else e31
        rows=lines(loader.read(f'data/{pair}/teach.jsonl'))
        refs=lines(loader.read(f'data/{pair}/eval-keys.jsonl'))
        assignments=[];questions=[];keys=[]
        for side,r in zip('ab',rows,strict=True):
            assert (r['case_id'] in development_ids)==(stage=='development')
            ref=next(x for x in refs if x['side']==side and x.get('view',x.get('template')) in ('teach','teaching'))
            fam=ref['family']
            m=re.match(r'.*Possible workers: ([^?]+?) or ([^.]+)\. Possible items: (.+?) or (.+?)\. Reply',r['question'])
            assert m,r['question']
            w0,w1,o0,o1=m.groups()
            workers=[w0,w1];objects=[o0,o1]
            w,obj=[f['answer'] for f in ref['fields']]
            natural_worker=next(x for x in workers if x.casefold()==w)
            alt=next(x for x in objects if x.casefold()!=obj)
            assignments.append(dict(side=side,pair=doc,id=f'{doc}-{side}-teaching',template='teaching',case_id=r['case_id'],question=r['question'],source=r['source'],format='two',worker=natural_worker,object=obj,alternative=alt,workers=workers,objects=objects))
            for name in ('teaching','listed','listed_rev','no_list'):
                ws,os=(workers[::-1],objects[::-1]) if name=='listed_rev' else (workers,objects)
                q=r['question'] if name=='teaching' else NO_LIST.format(family=fam) if name=='no_list' else INDEPENDENT.format(family=fam,w0=ws[0],w1=ws[1],o0=os[0],o1=os[1])
                if stage=='development' and name!='no_list':
                    prior={'teaching':'teach','listed':'independent','listed_rev':'independent_rev'}[name]
                    historic=next(t for t in archived if t['case_id']==r['case_id'] and t['template']==prior)
                    assert historic['question']==q and historic['source']==r['source']
                if name=='no_list':
                    assert all(not re.search(r'\b'+re.escape(term)+r'\b',q,re.I) for term in workers+objects)
                meta=dict(id=f'{doc}-{side}-{name}',case_id=r['case_id'],pair=doc,side=side,template=name,format='two')
                questions.append(dict(**meta,question=q,source=r['source']))
                keys.append(dict(**meta,family=fam,fields=ref['fields']))
        assert len(rows)==2 and assignments[0]['worker']==assignments[1]['worker'] and assignments[0]['object']==assignments[1]['alternative']
        for view in ['teaching','listed','listed_rev','no_list']:
            assert len({x['question'] for x in questions if x['template']==view})==1
        for ev,ek in zip(unrelated,unrelated_keys,strict=True):
            assert ev['id']==ek['id']
            questions.append(dict(ev,pair=doc));keys.append(dict(ek,pair=doc))
        dest=HERE/doc;dest.mkdir(exist_ok=True)
        for n,table in [('teach',assignments),('eval',questions),('eval-keys',keys)]:
            file=dest/(n+'.jsonl');write_rows(file,table);materials[str(file.relative_to(HERE))]=sha(file.read_bytes())
    provenance={f'Step{e.n}':e.used for e in (e29,e30,e31)}
    write(output,dict(stage=stage,documents=DEVELOPMENT if stage=='development' else RESERVED,files=materials,upstream=provenance,
                      identity_audit=dict(development_count=8,reserved_count=16,overlap=0,
                      reserved_id_digest=sha('\n'.join(sorted(reserved_ids)).encode())),
                      reserved_documents_evaluated_before_gate=0))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['development','reserved']);build(ap.parse_args().stage)
