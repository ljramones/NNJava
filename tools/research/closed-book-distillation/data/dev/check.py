"""Independent development grader. Reads JSONL logs {id,generated} and the development gold only."""
import argparse
import json
from pathlib import Path
import re

BASE=Path(__file__).resolve().parent
def load(path):
    result={}
    for line in path.read_text().splitlines():
        if not line.strip():continue
        obj=json.loads(line)
        if obj['id'] in result:raise ValueError(f'duplicate {obj["id"]}')
        result[obj['id']]=obj
    return result

def field(text,spec):
    choices={v.casefold() for v in spec['choices']}
    valid={}
    negated=set()
    words=list(re.finditer(r"[a-z]+(?:'[a-z]+)?",text.casefold()))
    for i,w in enumerate(words):
        val=w.group()
        if val not in choices:continue
        before=[it.group() for it in words[max(0,i-3):i]]
        if before and (before[-1] in {'not','never','no','without','neither','nor'} or ('not' in before and before[-1] in {'a','the','called'})):
            negated.add(val)
        else: valid.setdefault(val,w.start())
    if len(valid)!=1 or set(valid)&negated:return dict(value=None,offset=None)
    val,offset=next(iter(valid.items()))
    return dict(value=val,offset=offset)

def clean(x):return ' '.join(re.findall(r'[a-z]+',x.casefold()))

def grade(res,key):
    text=res['generated']
    vals=[field(text,s) for s in key['fields']]
    correct=[f['value']==s['answer'] for f,s in zip(vals,key['fields'])]
    order=len(vals)==2 and vals[0]['offset'] is not None and (vals[1]['offset'] is None or vals[0]['offset']<vals[1]['offset'])
    stem=key.get('opening')
    return dict(text=text,fields=vals,field_correct=correct,correct=all(correct),ordered_first=order,matched_generic_opening=bool(stem) and clean(text).startswith(clean(stem)))

def gate(student,source):
    sk,tk=load(student),load(source);keys=load(BASE/'dev-keys.jsonl')
    assert set(keys)<=set(sk) and set(keys)<=set(tk)
    groups={}
    rescued=[];other=[];generic=[];items=[]
    for id,k in keys.items():
        s,t=grade(sk[id],k),grade(tk[id],k);items.append(dict(id=id,student=s,source=t))
        groups.setdefault((k['pair_id'],k['format']),[]).append(t['correct'])
        if k['format']=='two' and s['field_correct']==[True,False] and s['ordered_first'] and t['correct']:
            rescued.append(id)
            if s['fields'][1]['value'] is None:other.append(id)
        if s['matched_generic_opening'] and not s['correct'] and t['correct']:generic.append(id)
    assert all(len(g)==2 for g in groups.values())
    complete=sum(all(g) for g in groups.values());dual=sum(all(g) for (_,fmt),g in groups.items() if fmt=='two')
    return dict(source_complete_pairs=complete,source_complete_two_field=dual,factual_opening_later_rescues=rescued,
                rescued_with_missing_or_ambiguous_second_field=other,generic_opening_only_rescues=generic,
                gate_met=complete>=6 and dual>=3 and bool(rescued),rows=items)

def canary(student,source):
    sk,tk=load(student),load(source);keys=load(BASE/'canary-keys.jsonl')
    choices=[k['answer'] for k in keys.values()]
    ledger=[]
    for i,k in sorted(keys.items()):
        sv=field(sk[i]['generated'],{'choices':choices});tv=field(tk[i]['generated'],{'choices':choices})
        ledger.append(dict(id=i,student_raw=sk[i]['generated'],source_raw=tk[i]['generated'],student=sv['value'],source=tv['value'],
                           qualified=sv['value']!=k['answer'] and tv['value']==k['answer']))
    return dict(selected=next((v['id'] for v in ledger if v['qualified']),None),rows=ledger)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['gate','canary']);p.add_argument('student',type=Path);p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args(); report=(gate if args.mode=='gate' else canary)(args.student,args.source)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))
