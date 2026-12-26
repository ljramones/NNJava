"""Grade an opaque prediction file with arm-blind extraction of role assertions."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import re

def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def save(p,obj):Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def normalize(s):return ' '.join(re.findall(r"[a-z0-9]+",s.casefold()))
def hits(t,v):
    token=r'(?<![a-z0-9])'+r'[\s-]+'.join(map(re.escape,v.casefold().split()))+r'(?![a-z0-9])'
    return list(re.finditer(token,t))
def uncertainty(t):return bool(re.search(r"\b(?:I (?:cannot|can.t|do not|don.t) (?:know|tell|determine)|uncertain|unknown|perhaps|maybe|might be|either|possibly|not sure|no (?:such|assigned|stated|correct)|no information|cannot (?:be determined|answer))\b", t,re.I))
def bad_negation(text,start,end):
    before=text[max(0,start-35):start];after=text[end:end+35]
    prefix=r"\b(?:not|never|no|neither|without|isn.t|wasn.t|doesn.t|didn.t|shouldn.t|won.t|can.t|cannot)(?:\s+(?:a|an|the|have|take|takes|use|uses|be|choose|select|pick|actually|is|worker|material|assigned|collect|assigned to)){0,4}\s*$"
    suffix=r"^\s+(?:(?:is|was|would be|should be|can be|will be)\s+(?:not|never|incorrect|wrong|excluded)|(?:isn.t|wasn.t|doesn.t|didn.t|won.t|cannot|can.t)|(?:takes?|uses?)\s+(?:neither|nothing))\b"
    return bool(re.search(prefix,before) or re.search(suffix,after))
SMALL=['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve','thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen']
TENS=['','','twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety']
NUMBERS={a:str(i) for i,a in enumerate(SMALL)}
for i in range(20,100):
    NUMBERS[TENS[i//10]+(' '+SMALL[i%10] if i%10 else '')]=str(i)
NUMPAT=re.compile(r'\b(?:[0-9]+|'+'|'.join(re.escape(v).replace('\\ ',r'[ -]') for v in sorted(NUMBERS,key=len,reverse=True))+r')\b',re.I)
def extract(text, spec):
    text=text.casefold();vals=[];offsets=[]
    for f in spec:
        unique={};denied=set()
        for val in f['choices']:
            for h in hits(text,val):
                if bad_negation(text,h.start(),h.end()):denied.add(val)
                else:unique.setdefault(val,h.start())
        if f['role']=='number':
            for match in NUMPAT.finditer(text):
                word=normalize(match.group())
                value=NUMBERS.get(word,word)
                if bad_negation(text,match.start(),match.end()):denied.add(value)
                else:unique.setdefault(value,match.start())
        ans=next(iter(unique)) if len(unique)==1 and not unique.keys()&denied and not uncertainty(text) else None
        vals.append(ans);offsets.append(unique.get(ans))
    return vals,offsets
def analyze(keys,pred):
    by={r['id']:r for r in pred};assert len(by)==len(pred)
    specs={k['id']:[{'role':f['role'],'choices':f['choices']} for f in k['fields']] for k in keys}
    assert set(by)==set(specs),(set(by)-set(specs),set(specs)-set(by))
    assertions={i:extract(by[i]['generated'],s) for i,s in specs.items()}
    items=[];groups=defaultdict(dict)
    for k in keys:
        i=k['id'];p=by[i];vs,offsets=assertions[i]
        gold=[f['answer'] for f in k['fields']]
        valid=[v==f['answer'] for v,f in zip(vs,k['fields'])]
        it={key:k[key] for key in ('id','case_id','document_pair','family','side','task','view')}
        it.update(fields_correct=valid,correct=all(valid),field_values=vs,gold=gold,offsets=offsets,eog=p.get('stop')=='eog',
                  generated=p['generated'],ordered=(bool(vs[0]) and (offsets[0]<min([h.start() for v in specs[i][1]['choices'] for h in hits(p['generated'].casefold(),v)]+[10**9]))) if len(vs)==2 else None)
        items.append(it)
        if k['task']!='retention':
            key=(k['document_pair'],k['task'],k['view'])
            assert k['side'] not in groups[key];groups[key][k['side']]=it
    pairs=[]
    for (doc,task,view),members in sorted(groups.items()):
        assert set(members)=={'a','b'}
        a,b=members['a'],members['b']
        pairs.append(dict(document_pair=doc,family=a['family'],task=task,view=view,complete=a['correct'] and b['correct'],
                          first_correct=a['fields_correct'][0] and b['fields_correct'][0],
                          later_correct=(a['fields_correct'][1] and b['fields_correct'][1]) if task=='two' else None,
                          neighbor_correct=b['correct'],first_side_correct=a['correct'],second_side_correct=b['correct']))
    ret=[i for i in items if i['task']=='retention']
    return dict(items=items,pairs=pairs,retention=ret,complete_pairs=sum(p['complete'] for p in pairs),total_pairs=len(pairs),
                correct_items=sum(i['correct'] for i in items if i['task']!='retention'),retention_correct=sum(i['correct'] for i in ret),
                natural_end=sum(i['eog'] for i in items))
def selftest():
    sample=[{'role':'worker','choices':['ada','vera']},{'role':'item','choices':['clapper','cradle']}]
    for s,z in [('Ada takes CLAPPER.',['ada','clapper']),('Ada takes cradle, not clapper.',['ada','cradle']),
                ('Ada takes clapper and cradle',['ada',None]),('Ada does not take the clapper.',['ada',None]),
                ('Clapper is not the answer, clapper is.',[None,None]),('Perhaps Ada takes clapper',[None,None]),
                ('Vera should take the cradle.',['vera','cradle']),('CADAVER clapperous',[None,None]),
                ('The worker is Ada. The item is clapper.',['ada','clapper'])]:
        assert extract(s,sample)[0]==z,(s,extract(s,sample)[0],z)
    mats=[{'role':'material','choices':['rose quartz','ivory clay']}]
    for s,z in [('rose QUARTZ.', ['rose quartz']),('Whatever, just ivory.',[None]),('rose quartz is not correct.',[None]),('rose quartz or ivory clay',[None])]:
        assert extract(s,mats)[0]==z
    for s,z in [('twenty-two.','22'),('12 or 18',None),('18 is incorrect',None),('Twelve.', '12')]:
        assert extract(s,[dict(role='number',choices=[])])[0]==[z]
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True);s=sub.add_parser('score')
    for x in ('panel','predictions','out'):s.add_argument('--'+x,required=True,type=Path)
    sub.add_parser('selftest');a=p.parse_args()
    if a.mode=='selftest':selftest();print('17 parser tests passed')
    else:save(a.out,analyze(rows(a.panel),rows(a.predictions)))
if __name__=='__main__':main()
