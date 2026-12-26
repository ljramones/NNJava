"""Blind cold generation scoring and independent re-creation of the fixed development/reserved gates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from collections import Counter,defaultdict
from grade import extract
from no_list import card,simple

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIMARY=('listed','listed_rev','no_list')
VIEWS=('teaching',*PRIMARY)
STUDENTS=('ordinary','fivefold')
ORDERS=('AB','BA')
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s]
def atom(p,v):p.write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
def dump_lines(p,v):p.write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in v))
def csvout(p,v):
    if not v:p.write_text('');return
    with p.open('w',newline='') as f:
        o=csv.DictWriter(f,fieldnames=v[0],lineterminator='\n')
        o.writeheader();o.writerows(v)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def role_specs(k):return [dict(role=f['role'],choices=sorted(f['choices'])) for f in k['fields']]
def scrub(text):
    return re.sub(r'\b(?:K[0-9A-F]{7}|R[0-9A-F]{9}|X[0-9A-F]{7}|U[0-9A-F]{7})\b','<ID>',text,flags=re.I)
def key_for(text,roles):
    return hashlib.sha256(json.dumps([text,roles],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def all_rows(docs):
    for doc in docs:
        folder=ROOT/'runs'/f'{doc}-cold'
        keys={r['id']:r for r in rows(ROOT/'data'/doc/'eval-keys.jsonl')}
        assert len(keys)==14
        for r in rows(folder/'answers.jsonl'):
            k=keys[r['id']];assert r['template']==k['template']
            yield doc,k,r
def blind(docs,out):
    extracts={};cards={}
    for doc,k,r in all_rows(docs):
        text=r['generated'];roles=role_specs(k);code=key_for(text,roles)
        if code not in extracts:
            vals,_=extract(text,roles)
            extracts[code]=dict(digest=code,values=vals)
        vals=extracts[code]['values']
        # Only assignment-complete candidates can receive no-list credit. Retain all
        # ambiguous texts irrespective of the actual wording, expected answer or head.
        if len(roles)==2 and all(v is not None for v in vals):
            c=card(scrub(text),[f['choices'] for f in roles])
            if simple(c) is None:cards[c['card']]=c
    dump_lines(out/'blind-extractions.jsonl',[extracts[k] for k in sorted(extracts)])
    dump_lines(out/'blind-cards.jsonl',[cards[k] for k in sorted(cards)])
    label=out/'labels.jsonl'
    if not cards and not label.exists():label.write_text('')
    return len(cards)
def freeze_labels(out):
    cs={r['card']:r for r in rows(out/'blind-cards.jsonl')}
    labels={r['card']:r for r in rows(out/'labels.jsonl')}
    assert set(cs)==set(labels),(set(cs)-set(labels),set(labels)-set(cs))
    for key,lab in labels.items():
        cspec=cs[key]
        if lab['status']=='single':
            assert lab['fields'][0] in cspec['known_workers'] and lab['fields'][1] in cspec['known_objects']
        else:
            assert lab['status'] in ('invalid','uncertain') and lab['fields']==[None,None]
        assert lab['reason']
    result={f:sha(out/f) for f in ['blind-cards.jsonl','blind-extractions.jsonl','labels.jsonl']}
    path=out/'labels-freeze.json'
    if path.exists():assert read(path)==result
    else:atom(path,result)
    return labels
def outcome(v):
    assert len(v)==2 and {r['side'] for r in v}=={'a','b'}
    return all(r['correct'] for r in v)
def evaluate(docs,out,stage):
    labels=freeze_labels(out);parsed={r['digest']:r['values'] for r in rows(out/'blind-extractions.jsonl')}
    details=[];groups=defaultdict(list)
    for doc,k,r in all_rows(docs):
        roles=role_specs(k);text=r['generated'];code=key_for(text,roles);vals=parsed[code]
        gold=[f['answer'] for f in k['fields']];word=k['template'];stop=r['stop']
        assert stop in ('cap','eog') and len(r['emitted_ids'])<=32 and (stop=='eog' or len(r['emitted_ids'])==32)
        semantic=None
        if word=='no_list' and all(v is not None for v in vals):
            c=card(scrub(text),[f['choices'] for f in roles]);semantic=simple(c)
            if semantic is None:semantic=labels[c['card']]['fields']
        strict=vals==gold and (word!='no_list' or semantic==gold)
        it=dict(doc=doc,arm=r['arm'],order=r['order'],step=r['step'],id=r['id'],case_id=k['case_id'],template=word,side=k['side'],generated=text,
                emitted_ids=r['emitted_ids'],stop=stop,extracted=vals,gold=gold,strict_assignment=bool(strict),correct=bool(strict and stop=='eog'),
                blind_key=code,semantic_no_list=semantic)
        details.append(it);groups[(doc,r['arm'],r['order'],r['step'])].append(it)
    dump_lines(out/'items.jsonl',details)
    csvout(out/'cold-answers.csv',[{k:v for k,v in x.items() if k not in ('emitted_ids','blind_key','semantic_no_list')} for x in details])
    summaries=[];pairrows=[];registry={};passed_source={}
    for doc in docs:
        fit=ROOT/'runs'/f'{doc}-fit'/'source.json'; passed_source[doc]=bool(read(fit)['passed'])
    for (doc,arm,order,step),grp in sorted(groups.items()):
        assert len(grp)==len({r['id'] for r in grp})
        assignment=[r for r in grp if r['template']!='retention']
        assert len(assignment)==8
        ret={r['id']:r['correct'] for r in grp if r['template']=='retention'}
        assert len(ret)==(6 if arm in (*STUDENTS,'initial') else 0)
        per={}
        for view in VIEWS:
            entry=sorted([r for r in assignment if r['template']==view],key=lambda r:r['side'])
            both=outcome(entry);per[view]=both;a,b=entry
            pairrows.append(dict(doc=doc,arm=arm,order=order,step=step,wording=view,both_correct=both,
                                 a_correct=a['correct'],a_stop=a['stop'],a_answer=a['generated'],b_correct=b['correct'],b_stop=b['stop'],b_answer=b['generated']))
        row=dict(doc=doc,arm=arm,order=order,step=step,source_teaching_pass=passed_source[doc],primary_pass=all(per[x] for x in PRIMARY),**per,
                 assignment_correct=sum(r['correct'] for r in assignment),capped=sum(r['stop']=='cap' for r in grp),
                 retention_pass=sum(ret.values()),retention_n=len(ret))
        summaries.append(row);registry[(doc,arm,order,step)]=(row,ret)
    csvout(out/'pair-answers.csv',pairrows)
    deltas=[];lost={};statuses={}
    for doc in docs:
        have=set(k[1] for k in groups if k[0]==doc)
        assert have==({'source','teacher1','teacher5','ordinary','fivefold','initial'} if passed_source[doc] else {'source'}),(doc,have)
        for order in ORDERS:
            for step in [0,48,96]:
                if not passed_source[doc]:
                    delta=dict(doc=doc,order=order,step=step,source_teaching_pass=False,ordinary_pass=False,fivefold_pass=False,
                               delta=0,lost_controls=[],gained_controls=[],lost_assignment_ids=[],gained_assignment_ids=[])
                else:
                    baseline=('initial','shared',0) if step==0 else ('ordinary',order,step)
                    candidate=('initial','shared',0) if step==0 else ('fivefold',order,step)
                    base,br=registry[(doc,*baseline)];cand,cr=registry[(doc,*candidate)]
                    def byid(head):return {r['id']:r['correct'] for r in groups[(doc,*head)] if r['template']!='retention'}
                    bg,cg=byid(baseline),byid(candidate)
                    assert bg.keys()==cg.keys() and len(bg)==8 and br.keys()==cr.keys() and len(br)==6
                    delta=dict(doc=doc,order=order,step=step,source_teaching_pass=True,ordinary_pass=base['primary_pass'],fivefold_pass=cand['primary_pass'],
                               delta=int(cand['primary_pass'])-int(base['primary_pass']),lost_controls=sorted(k for k in br if br[k] and not cr[k]),
                               gained_controls=sorted(k for k in br if cr[k] and not br[k]),lost_assignment_ids=sorted(k for k in bg if bg[k] and not cg[k]),
                               gained_assignment_ids=sorted(k for k in bg if cg[k] and not bg[k]))
                deltas.append(delta)
    for order in ORDERS:
        subset=[r for r in deltas if r['order']==order and r['step']==96]
        assert len(subset)==len(docs)
        wins=[r['doc'] for r in subset if r['delta']==1];losses=[r['doc'] for r in subset if r['delta']==-1]
        reg=sum(len(r['lost_controls']) for r in subset)
        n=sum(r['fivefold_pass'] for r in subset);nb=sum(r['ordinary_pass'] for r in subset)
        statuses[order]=dict(fivefold=n,ordinary=nb,net_document_gain=n-nb,document_gains=wins,document_losses=losses,new_control_failures=reg)
        assert n-nb==len(wins)-len(losses)
    qualifies=all(r['net_document_gain']>=1 for r in statuses.values()) if stage=='development' else all(r['fivefold']>=4 and r['net_document_gain']>=2 and r['new_control_failures']==0 for r in statuses.values())
    csvout(out/'documents.csv',summaries);csvout(out/'comparisons.csv',deltas)
    tree=dict(stage=stage,document_ids=docs,source_teaching_pass=passed_source,primary_wordings=PRIMARY,orders=statuses,qualifies=qualifies,
              natural_stop_required=True,free_answers=len(details),manual_cards=len(labels))
    atom(out/'verdict.json',tree)
    print(json.dumps(tree,indent=2))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['blind','evaluate']);ap.add_argument('stage',choices=['development','reserved']);args=ap.parse_args()
    stage=args.stage;out=HERE/stage;out.mkdir(exist_ok=True)
    docs=read(ROOT/'data'/f'{stage}-manifest.json')['documents']
    if args.phase=='blind':
        print('Blind cards',blind(docs,out))
    else:evaluate(docs,out,stage)
if __name__=='__main__':main()
