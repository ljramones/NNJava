"""Seal raw identities, extract fields blind, then join the held-out keys and score."""
import argparse
import hashlib
import itertools
import json
import random
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
from parse import parse, normalize, COLORS
from statistics27 import mean, summarize, holm

PANELS=('reserved','late','retention')
ARMS=('parent','ordinary','first','adaptive')
def readlines(p):return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]
def lines(p,rows):
    with p.open('w') as f:
        for row in rows:f.write(json.dumps(row,sort_keys=True,ensure_ascii=False)+'\n')
def save(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
def keytab(sealed):
    tab={}
    for panel in PANELS:
        for row in readlines(sealed/(panel+'-keys.jsonl')):
            assert row['id'] not in tab
            r=dict(row,panel=panel)
            if panel=='reserved':
                r['fields']=[dict(type='color',answer=r['answer'],choices=COLORS)]
            if panel=='retention':
                r['fields']=[dict(type=r['category'],answer=r['answer'],choices=[])]
            assert r['fields']
            tab[r['id']]=r
    return tab

def prepare(sealed,inputs,out):
    out.mkdir(parents=True,exist_ok=True)
    k=keytab(sealed)
    # The parser receives only gold-independent field vocabularies, keyed by item id.
    specs={i:dict(fields=[dict(type=f['type'],choices=sorted(f['choices'])) for f in r['fields']],category=r.get('category')) for i,r in k.items()}
    save(out/'parser-specs.json',specs)
    assert set(inputs)==set(ARMS)
    mapping={};allrows=[]
    for arm,p in inputs.items():
        a=readlines(p)
        assert len(a)==len(k) and {r['id'] for r in a}==set(k), (arm,len(k),len(a))
        for row in a:
            # Deterministic opaque per-output identifiers, never passed to the extractor.
            token=hashlib.sha256(('step27/score/1/'+arm+'/'+row['id']).encode()).hexdigest()[:20]
            assert token not in mapping
            mapping[token]=arm
            allrows.append(dict(token=token,id=row['id'],generated=row['generated']))
    save(out/'arm-key.json',mapping)
    lines(out/'blind-predictions.jsonl',sorted(allrows,key=lambda x:x['token']))

def grade(out):
    specs=json.loads((out/'parser-specs.json').read_text())
    results=[]
    for r in readlines(out/'blind-predictions.jsonl'):
        fields,positions=parse(r['generated'],specs[r['id']])
        results.append(dict(**r,assertions=fields,offsets=positions))
    lines(out/'blind-assertions.jsonl',results)

def late_ix(r):
    if r['panel']!='late':return None
    f=r['fields']
    if len(f)>1:return len(f)-1
    if str(f[0].get('position_tag',r.get('position_tag',''))).lower()=='late':return 0
    return None

def same_opening(text,r):
    op=r.get('opening')
    if not isinstance(op,str) or not op.strip():return None
    return normalize(text).lstrip(' “\"').startswith(normalize(op).rstrip(' .,:;'))

def assemble(sealed,out):
    gold=keytab(sealed);ids=json.loads((out/'arm-key.json').read_text());items=[];pairs={}
    for p in readlines(out/'blind-assertions.jsonl'):
        r=gold[p['id']];arm=ids[p['token']]
        fact=[v==normalize(str(f['answer'])) for v,f in zip(p['assertions'],r['fields'],strict=True)]
        late=late_ix(r)
        rec=dict(**p,arm=arm,panel=r['panel'],task=r.get('task',r.get('category')),
                 gold=[str(f['answer']) for f in r['fields']],fields_correct=fact,correct=all(fact),
                 late_field_index=late,late_correct=fact[late] if late is not None else None,
                 opening_match=same_opening(p['generated'],r),
                 prescribed_order=(p['offsets'][0]<p['offsets'][1] if len(fact)>1 and all(x is not None for x in p['offsets']) else None))
        if r['panel']!='retention':
            pair=(str(r['document_pair']),r['task'],str(r['wording']))
            rec.update(document_pair=pair[0],family=r['family'],side=r['side'],wording=r['wording'],
                       changed_field=r.get('changed_field'))
            key=(arm,r['panel'],pair)
            pairs.setdefault(key,[]).append(rec)
        items.append(rec)
    agg={}
    for (arm,panel,k),side in sorted(pairs.items()):
        assert len(side)==2 and len({str(i['side']) for i in side})==2,(arm,panel,k)
        lates=[i['late_correct'] for i in side]
        assert (lates[0] is None)==(lates[1] is None)
        agg[arm,panel,k]=dict(doc=k[0],family=side[0]['family'],task=k[1],wording=k[2],ids=[row['id'] for row in side],complete=all(r['correct'] for r in side),
            late_pair_complete=all(lates) if None not in lates else None,changed_field=side[0]['changed_field'],late_field=side[0]['late_field_index'])
    lines(out/'item-scores.jsonl',items)
    lines(out/'pair-scores.jsonl',[dict(arm=a,panel=p,**v) for (a,p,k),v in agg.items()])
    return items,agg

def arm_results(items,agg):
    allarms={}
    for arm in ARMS:
        a={}
        for panel in PANELS:
            ii=[r for r in items if r['arm']==arm and r['panel']==panel];bb=[v for (who,pp,k),v in agg.items() if who==arm and pp==panel]
            o=dict(correct_items=sum(r['correct'] for r in ii),total_items=len(ii))
            if panel!='retention':
                o.update(complete_pairs=sum(v['complete'] for v in bb),total_pairs=len(bb))
                for field in ('family','task','wording'):
                    o['by_'+field]={str(f):dict(complete=sum(v['complete'] for v in bb if v[field]==f),total=sum(v[field]==f for v in bb)) for f in sorted({v[field] for v in bb})}
            else:
                o['by_category']={c:dict(correct=sum(i['correct'] for i in ii if i['task']==c),total=sum(i['task']==c for i in ii)) for c in sorted({i['task'] for i in ii})}
            if panel=='late':
                lx=[v for v in bb if v['late_pair_complete'] is not None]
                two=[i for i in ii if len(i['fields_correct'])==2]
                changed=[v for v in lx if v['changed_field']==v['late_field']]
                inv=[v for v in lx if v['changed_field'] is not None and v['changed_field']!=v['late_field']]
                op=[i for i in ii if i['opening_match'] is not None]
                op_late=[i for i in op if i['late_field_index']==0]
                o.update(late_pair_complete=sum(v['late_pair_complete'] for v in lx),late_pair_total=len(lx),
                        changing_late_pair_complete=sum(v['late_pair_complete'] for v in changed),changing_late_pair_total=len(changed),
                        invariant_late_pair_complete=sum(v['late_pair_complete'] for v in inv),invariant_late_pair_total=len(inv),
                        two_field_items=len(two),two_field_correct_early=sum(i['fields_correct'][0] for i in two),
                        two_field_correct_late=sum(i['fields_correct'][1] for i in two),
                        two_field_correct_first_wrong_second=sum(i['fields_correct']==[True,False] for i in two),
                        two_field_both_correct=sum(i['correct'] for i in two),
                        two_fields_recognized_in_requested_order=sum(i['prescribed_order'] is True for i in two),
                        fixed_opening_matches=sum(i['opening_match'] for i in op),fixed_opening_items=len(op),
                        late_single_correct_opening_wrong_fact=sum(i['opening_match'] and not i['correct'] for i in op_late))
            a[panel]=o
        allarms[arm]=a
    return allarms

def contrast(agg,arm,ref,panel,metric):
    cand={k:v for (a,p,k),v in agg.items() if a==arm and p==panel and v[metric] is not None}
    ctrl={k:v for (a,p,k),v in agg.items() if a==ref and p==panel and v[metric] is not None}
    assert cand.keys()==ctrl.keys() and cand
    d=defaultdict(list);f={};trans=Counter()
    for k,v in cand.items():
        c=int(v[metric]);b=int(ctrl[k][metric]);d[v['doc']].append(c-b);f[v['doc']]=v['family']
        trans[('both_failed','gained','lost','both_correct')[(b<<1)+c]]+=1
    delta={k:Fraction(sum(x),len(x)) for k,x in d.items()}
    return dict(**summarize(sorted(d),delta,f),transitions={k:trans[k] for k in ['gained','lost','both_correct','both_failed']},total_subpairs=len(cand))

def report(sealed,out,retention_queries, qualification=None):
    items,agg=assemble(sealed,out)
    summary=arm_results(items,agg);save(out/'scores.json',summary)
    comps={}
    for ref,arm in itertools.combinations(ARMS,2):
        for panel in ('reserved','late'):
            for metric in (('complete',) if panel=='reserved' else ('complete','late_pair_complete')):
                comps[f'{arm}/{ref}/{panel}/{metric}']=contrast(agg,arm,ref,panel,metric)
    primary={k:v['exact_two_sided_p'] for k,v in comps.items() if '/parent/' in k and k.endswith('/complete')}
    assert len(primary)==6
    for k,p in holm(primary).items():comps[k]['holm_p_over_six']=p
    save(out/'comparisons.json',comps)
    ledger=[]
    for ref,arm in itertools.combinations(ARMS,2):
        for (who,panel,k),v in agg.items():
            if who!=arm:continue
            other=agg[ref,panel,k]
            for metric in ('complete','late_pair_complete'):
                if v[metric] is None:continue
                state='gained' if v[metric] and not other[metric] else 'lost' if other[metric] and not v[metric] else 'both_correct' if v[metric] else 'both_failed'
                ledger.append(dict(arm=arm,ref=ref,panel=panel,metric=metric,document_pair=k[0],task=k[1],wording=k[2],ids=v['ids'],change=state))
    lines(out/'pair-transitions.jsonl',ledger)
    eligible=[k for k in primary if comps[k]['holm_p_over_six']<=.05 and comps[k]['paired_95_ci'][0]>0]
    retention={};rq={r['id']:r['question'] for r in readlines(retention_queries)}
    for ref,arm in itertools.combinations(ARMS,2):
        ix={(i['arm'],i['id']):i for i in items if i['panel']=='retention'}
        changes=[]
        for id,q in rq.items():
            a,b=ix[arm,id],ix[ref,id]
            if a['correct']!=b['correct']:
                changes.append(dict(id=id,question=q,gold=a['gold'],category=a['task'],ref_text=b['generated'],arm_text=a['generated'],change='gained' if a['correct'] else 'lost'))
        retention[arm+'/'+ref]=dict(gained=sum(r['change']=='gained' for r in changes),lost=sum(r['change']=='lost' for r in changes),affected_items=changes)
    save(out/'retention-transitions.json',retention)
    ac=[comps['adaptive/'+ref+'/late/late_pair_complete'] for ref in ('ordinary','first')]
    better=all(c['paired_95_ci'][0]>0 and c['exact_two_sided_p']<=.05 for c in ac)
    comparable=all(c['paired_95_ci'][0]>=-.05 for c in ac)
    q=json.loads(qualification.read_text()) if qualification else {}
    budget=q.get('equal_budgets') is True
    cheaper=q.get('credible_cost_reduction_both') is True
    verdict=dict(advance_larger_training=bool(eligible),qualifying_gains=eligible,
        training_budget_equality_verified=budget,adaptive_late_superior_to_both=better,
        adaptive_late_noninferior_to_both_at_minus_5pp=comparable,
        demonstrated_lower_cost_than_both=cheaper,
        prefer_adaptive=budget and any(k.startswith('adaptive/') for k in eligible) and (better or (comparable and cheaper)),
        retention_losses={a:retention[a+'/parent']['lost'] for a in ARMS[1:]})
    save(out/'decision.json',verdict);print(json.dumps(verdict))

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('prepare');a.add_argument('sealed',type=Path);a.add_argument('out',type=Path)
    for arm in ARMS:a.add_argument('--'+arm,type=Path,required=True)
    a=sub.add_parser('grade');a.add_argument('out',type=Path)
    a=sub.add_parser('report');a.add_argument('sealed',type=Path);a.add_argument('out',type=Path);a.add_argument('retention_queries',type=Path);a.add_argument('--qualification',type=Path)
    args=p.parse_args()
    if args.mode=='prepare':prepare(args.sealed,{a:getattr(args,a) for a in ARMS},args.out)
    if args.mode=='grade':grade(args.out)
    if args.mode=='report':report(args.sealed,args.out,args.retention_queries,args.qualification)
if __name__=='__main__':main()
