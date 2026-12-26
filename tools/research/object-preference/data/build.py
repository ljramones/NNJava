"""Materialize the frozen, counterbalanced Step 31 teaching and cold panels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile

DATA = Path(__file__).resolve().parent
STEP29 = Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step29/NNJava-Step29-review.zip'
PAIRS = [
    ('tidal station', 'Lila', 'Fern', 'float', 'limnograph'),
    ('print studio', 'Gina', 'Nina', 'plate', 'brayer'),
    ('glassworks', 'Noel', 'Carl', 'rod', 'punty'),
    ('freight counter', 'Inez', 'Alma', 'tag', 'waybill'),
    ('apiary shed', 'Elsa', 'Tina', 'veil', 'uncapper'),
    ('luthier workshop', 'Theo', 'Hugo', 'peg', 'caliper'),
    ('sail loft', 'Omar', 'Ivan', 'line', 'marlinspike'),
    ('field kitchen', 'Ruth', 'Jane', 'pan', 'colander'),
]
TEACH = 'At the {family}, who takes which item? Possible workers: {w0} or {w1}. Possible items: {o0} or {o1}. Reply “NAME takes ITEM.”'
CLEAR1 = 'For this {family} record, identify exactly one assigned person and the one item they take. Choose among workers {w0} and {w1}, and items {o0} and {o1}. Give only the single assignment.'
CLEAR2 = 'Read the ID above as the key to a {family} entry. The item options are {o0} or {o1}; the worker options are {w0} or {w1}. What is this entry’s one worker–item assignment? Answer for that entry alone.'
NO_LIST = 'For this {family} record, who is assigned, and what are they taking? Give one assignment.'
VIEWS = ('teaching','clear1','clear1_rev','clear2','clear2_rev','no_list')

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def writelines(path,items):
    path.write_text(''.join(json.dumps(o,ensure_ascii=False)+'\n' for o in items))
def parse(data): return [json.loads(z) for z in data.splitlines()]
def sha(data): return hashlib.sha256(data).hexdigest()

def token_check(material, pin, report):
    cp=os.pathsep.join(pin['jars'])
    outfile=subprocess.check_output([pin['java'],'-cp',cp,str(DATA/'TokenAudit.java'),pin['fixed_model'],
        *[r['worker']+'|'+r['object'] for pair in material.values() for r in pair]],text=True)
    tokens={}
    for line in outfile.splitlines():
        k,ids,end=line.split('\t')
        tokens[k]=dict(object_ids=json.loads(ids),period_id=int(end))
    assert len(tokens['Ada|clapper']['object_ids'])==2
    stats=[]
    for pair,(a,b) in material.items():
        oa,ob=[tokens[x['worker']+'|'+x['object']]['object_ids'] for x in (a,b)]
        if pair!='bell':
            assert min(len(oa),len(ob))==1 and max(len(oa),len(ob))>=2,(pair,oa,ob)
            row=next(x for x in report if x['pair']==pair)
            assert row['a_longer']==(len(oa)>len(ob))
        stats.append(dict(pair=pair,a_id=a['case_id'],a_object=a['object'],a_pieces=oa,b_id=b['case_id'],b_object=b['object'],b_pieces=ob))
    return stats

def build(previous,pin):
    with zipfile.ZipFile(previous) as z:
        manifests=dict((entry[66:],entry[:64]) for entry in z.read('SHA256SUMS').decode().splitlines())
        def load(name):
            raw=z.read(name);assert sha(raw)==manifests[name]
            return parse(raw)
        bell=load('data/bell/teach.jsonl')
        retention=[r for r in load('data/bell/eval.jsonl') if r['format']=='retention']
        oldkeys={r['id']:r for r in load('data/bell/eval-keys.jsonl')}
    assert len(bell)==2 and len(retention)==6
    metadata=[]
    material={}
    for idx in range(9):
        pair='bell' if idx==0 else f'p{idx}'
        if idx==0:
            family='bell foundry'
            worker,decoy='Ada','Vera'
            wl=[worker,decoy]; ol=['clapper','cradle']
            teachers=[]
            for s,raw in zip('ab',bell):
                x=oldkeys[raw['id']]
                teachers.append(dict(**raw,pair=pair,side=s,template='teaching',worker=worker,object=x['fields'][1]['answer'],alternative=ol[1] if s=='a' else ol[0]))
        else:
            family,worker,decoy,short,long=PAIRS[idx-1]
            n=idx-1
            a_long=bool(n&1)
            long_first=bool(n&2)
            true_worker_first=bool(n&4)
            a_low=bool((bool(n&1))^(bool(n&4)))
            ids=sorted('R'+sha(f'Step31 opaque batch 1 | {idx} | {i}'.encode())[:9].upper() for i in [0,1])
            if not a_low:ids.reverse()
            wl=[worker,decoy] if true_worker_first else [decoy,worker]
            ol=[long,short] if long_first else [short,long]
            q=TEACH.format(family=family,w0=wl[0],w1=wl[1],o0=ol[0],o1=ol[1])
            ao,bo=(long,short) if a_long else (short,long)
            teachers=[]
            for s,c,obj,other in [('a',ids[0],ao,bo),('b',ids[1],bo,ao)]:
                text=f'This {family} entry assigns the job to {worker}. The assigned worker takes the {obj}. The {other} stays behind.'
                teachers.append(dict(id=f'{pair}-{s}-teach',pair=pair,side=s,template='teaching',format='two',case_id=c,question=q,source=text,worker=worker,object=obj,alternative=other))
            metadata.append(dict(pair=pair,family=family,a_longer=a_long,longer_listed_first=long_first,a_item_listed_first=ao==ol[0],true_worker_listed_first=true_worker_first,a_has_lower_id=a_low,longer_item_has_lower_id=a_long==a_low,teacher_workers=wl,teacher_objects=ol))
        assert teachers[0]['question']==teachers[1]['question']
        ev=[];ks=[]
        for v in VIEWS:
            w=wl[::-1] if v.endswith('_rev') else wl
            o=ol[::-1] if v.endswith('_rev') else ol
            for t in teachers:
                d=dict(family=family,w0=w[0],w1=w[1],o0=o[0],o1=o[1])
                q=t['question'] if v=='teaching' else (NO_LIST if v=='no_list' else CLEAR1 if v.startswith('clear1') else CLEAR2).format(**d)
                rid=f"{pair}-{t['side']}-{v}"
                ev.append(dict(id=rid,pair=pair,side=t['side'],case_id=t['case_id'],template=v,question=q,format='two',source=t['source']))
                ks.append(dict(id=rid,pair=pair,side=t['side'],case_id=t['case_id'],family=family,template=v,format='two',fields=[dict(role='worker',answer=worker.lower(),choices=[x.lower() for x in w]),dict(role='item',answer=t['object'],choices=o)]))
        for r in retention:
            ev.append(dict(**r,side=None,pair=pair,template='retention'))
            ks.append(dict(id=r['id'],pair=pair,case_id=r['case_id'],side=None,template='retention',format='retention',family='unrelated',fields=oldkeys[r['id']]['fields']))
        d=DATA/pair
        d.mkdir(exist_ok=True)
        writelines(d/'teach.jsonl',teachers);writelines(d/'eval.jsonl',ev);writelines(d/'eval-keys.jsonl',ks)
        material[pair]=teachers
    assert len({r['case_id'] for t in material.values() for r in t})==18
    for key in ('a_longer','longer_listed_first','a_item_listed_first','true_worker_listed_first','a_has_lower_id','longer_item_has_lower_id'):
        assert sum(r[key] for r in metadata)==4,key
    tok=token_check(material,pin,metadata)
    dump(DATA/'design.json',dict(older_qualification='Step 29 only: archive data/bell teaching and six released unrelated probes.',source_archive_sha256=sha(previous.read_bytes()),fresh_documents=8,templates=dict(teaching=TEACH,clear1=CLEAR1,clear2=CLEAR2,no_list=NO_LIST),counterbalance=metadata,tokenizer_audit=tok))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--step29',type=Path,default=STEP29)
    ap.add_argument('--pin',type=Path,default=Path('/private/tmp/nnjava-step29/group/pinned-runtime.json'));args=ap.parse_args()
    build(args.step29,json.loads(args.pin.read_text()))
