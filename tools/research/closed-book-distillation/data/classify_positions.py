"""Classify training rollouts by emitted word spans using only the teaching records and vocabulary."""
import argparse
import collections
import json
from pathlib import Path
import re
from build_fixture import ROOT,read,decode_doc,render
def truths():
    docs=read(ROOT/'train/original-teaching-documents.jsonl')
    result={}
    for i,r in enumerate(docs):
        d=decode_doc(r)
        for n,(_,fmt,fields,*_) in enumerate(render(d,i//2,False,'train')):
            if not fields:
                obj=d['other' if fmt=='short' else 'assigned']
                answers={'color':d['attrs'][obj]}
            else:answers={t['type']:t['answer'] for t in fields}
            result[f't-{i:03d}-{n}']={k:v.casefold() for k,v in answers.items()}
    for r in read(ROOT/'dev/canary-keys.jsonl'):result[r['id']]={'color':r['answer']}
    return result

def spans(group,expected,lex):
    text='';offsets=[]
    for p in group:
        begin=len(text)
        if not p['eog']:text+=p['piece']
        offsets.append((begin,len(text)))
    words=[]
    for word in re.finditer(r'(?<![\w])(?:[a-z]+)(?![\w])',text,flags=re.I):
        w=word.group().casefold()
        if w in lex:
            typ=lex[w]
            verdict='expected' if w==expected.get(typ) else 'different_value' if typ in expected else 'outside_requested_role'
            words.append((word.start(),word.end(),typ,verdict))
    result=[]
    for p,(a,b) in zip(group,offsets):
        hit=[(typ,verdict) for lo,hi,typ,verdict in words if lo<b and hi>a]
        if p['eog']:cat='termination';verdict='none'
        elif not hit:cat='ordinary';verdict='none'
        else:cat='+'.join(sorted({x[0] for x in hit}));verdict='+'.join(sorted({x[1] for x in hit}))
        result.append((cat,verdict))
    return result

def run(path,out):
    gold=truths()
    dom=json.loads((ROOT/'token-field-lexicon.json').read_text())
    # Add familiar off-inventory colors so common wrong answers remain visible.
    dom['color']+=['yellow','orange','grey','gray','purple','violet','pink','white','brown','gold','teal','beige','cyan']
    lex={w.casefold():k for k,words in dom.items() for w in words}
    counter=collections.Counter();totals=collections.Counter();bypos=collections.Counter();bywork=collections.Counter()
    def process(group):
        if not group:return
        for p,(cat,v) in zip(group,spans(group,gold[group[0]['id']],lex)):
            tc='source' if p['teacher'] else 'student'
            counter[cat,tc,v]+=1;totals[tc]+=1
            bypos[cat,('initial' if not p['pos'] else 'later'),tc]+=1
            fmt={'0':'short','1':'sentence','2':'two'}.get(p['id'].split('-')[-1],'canary') if p['id'].startswith('t-') else 'canary'
            decision='different_argmax' if p['student_top']!=p['source_top'] else 'same_argmax'
            bywork[fmt,cat,tc,decision]+=1
    buf=[];previous=None
    with path.open() as f:
        for line in f:
            p=json.loads(line)
            key=(p['id'],p['epoch'],p['rollout'],p['update_before'])
            if previous!=key:process(buf);buf=[];previous=key
            assert p['pos']==len(buf)
            buf.append(p)
    process(buf)
    result=dict(positions=sum(totals.values()),selected=dict(totals),categories=[
        dict(category=k,selected=tc,lexical_relation_to_expected_value=v,positions=n)
        for (k,tc,v),n in sorted(counter.items())],initial_later=[
        dict(category=k,position=po,selected=tc,positions=n) for (k,po,tc),n in sorted(bypos.items())],
        by_format_and_argmax=[dict(format=fmt,category=cat,selected=tc,token_agreement=decision,positions=n)
                              for (fmt,cat,tc,decision),n in sorted(bywork.items())],
        method='Concatenated text within each rollout only, word boundaries matched case-insensitively against fixed factual names/colors. Every subtoken overlapping the fact word is counted; EOG supersedes text. Expected means lexical identity with a requested value, and does not certify that the whole answer asserted it. Truncated out-of-vocabulary fragments and ordinary words fall under ordinary. Both forwards are evaluated at every loss-bearing position, independently of selection count.')
    out.write_text(json.dumps(result,indent=2)+'\n');return result

def test():
    rows=[dict(piece=s,eog=e) for s,e in [('Mark ',False),('Ri',False),('vu',False),(' BLUE',False),(' form',False),('sand',False),('red',False),('',True)]]
    observed=spans(rows,{'object':'rivu','color':'red'},{'rivu':'object','blue':'color','red':'color'})
    assert observed==[('ordinary','none'),('object','expected'),('object','expected'),('color','different_value'),('ordinary','none'),('ordinary','none'),('ordinary','none'),('termination','none')],observed
    assert len(truths())==194
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('input',type=Path,nargs='?');ap.add_argument('out',type=Path,nargs='?');a=ap.parse_args()
    test()
    if a.input:print(json.dumps(run(a.input,a.out)['selected']))
    else:print('Span and field classification self-check passed.')
