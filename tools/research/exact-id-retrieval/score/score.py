"""Reproduce Step 35 blind factual scoring, update checks and deliberate wrong-source diagnosis."""
import argparse
from base64 import b64decode
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from grade import extract
from no_list import card, simple

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'out'
VIEWS=('listed','listed_rev','no_list')
PRIMARY=('direct','lookup','id-alone')
PHASES=('baseline','live-update','reopened')
END={128001,128008,128009}

def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l]

def save(p,v):
    p.write_text(json.dumps(v,sort_keys=True,indent=2,ensure_ascii=False)+'\n')

def dump(p,records):
    p.write_text(''.join(json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n' for x in records))

def table(p,records):
    with p.open('w',newline='') as f:
        if records:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
            w.writeheader()
            for r in records:
                w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def reads(p):
    return json.loads(p.read_text())

def read_generations():
    records=[]
    for phase in ('baseline','reopened'):
        p=ROOT/'runs'/phase/'answers.jsonl'
        for r in rows(p):
            if r['route']=='sibling-text' or (r['phase'] in PHASES and r['example_key']!='missing'):
                records.append(r)
    return records

def role_spec(v):
    return [dict(role='worker',choices=v['workers']),dict(role='item',choices=v['objects'])]

def identity(text,spec):
    return hashlib.sha256(json.dumps([text,spec],ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def scrub(text):
    return re.sub(r'\b(?:PX35-[A-F0-9]{12}|K[A-F0-9]{7})\b','<ID>',text,flags=re.I)

def blind():
    OUT.mkdir(exist_ok=True)
    vocab={x['example_key']:x for x in rows(HERE/'vocabulary.jsonl')}
    cards={}
    extracts={}
    for r in read_generations():
        v=vocab[r['example_key']]
        text=r.get('generated')
        if not isinstance(text,str):
            continue
        spec=role_spec(v)
        k=identity(text,spec)
        if k not in extracts:
            values,_=extract(text,spec)
            extracts[k]=dict(digest=k,fields=values)
        if None not in extracts[k]['fields']:
            c=card(scrub(text),[v['workers'],v['objects']])
            if simple(c) is None:cards[c['card']]=c
    dump(OUT/'blind-extractions.jsonl',[extracts[k] for k in sorted(extracts)])
    dump(OUT/'blind-cards.jsonl',[cards[k] for k in sorted(cards)])
    if not cards and not (OUT/'labels.jsonl').exists():dump(OUT/'labels.jsonl',[])
    print('Unique blind cards',len(cards))

def freeze():
    cards={x['card']:x for x in rows(OUT/'blind-cards.jsonl')}
    labels={x['card']:x for x in rows(OUT/'labels.jsonl')}
    assert labels.keys()==cards.keys()
    for k,l in labels.items():
        assert l['status'] in ('single','invalid','uncertain') and l['reason']
        if l['status']=='single':
            assert l['fields'][0] in cards[k]['known_workers'] and l['fields'][1] in cards[k]['known_objects']
        else:assert l['fields']==[None,None]
    frozen={p:digest(OUT/p) for p in ('blind-cards.jsonl','blind-extractions.jsonl','labels.jsonl')}
    target=OUT/'labels-freeze.json'
    if target.exists():assert reads(target)==frozen
    else:save(target,frozen)
    return labels

def oracle():
    manifests={}
    for version in (1,2):
        data={}
        for line in (ROOT/'data'/f'direct-v{version}.tsv').read_text().splitlines():
            rid,rev,ref=line.split('\t')
            data[rid]=(int(rev),hashlib.sha256(b64decode(ref)).hexdigest())
        manifests[version]=data
    return manifests

def evaluate():
    labels=freeze()
    extracted={r['digest']:r['fields'] for r in rows(OUT/'blind-extractions.jsonl')}
    keys={r['example_key']:r for r in rows(HERE/'keys.jsonl')}
    ledger=read_generations()
    canonical=oracle()
    routes=reads(ROOT/'data/routes.json')
    by={}
    for r in ledger:
        k=(r['phase'],r['route'],r['example_key'])
        assert k not in by,k
        by[k]=r
    expected=set()
    for phase in PHASES:
        tested=list(keys) if phase=='baseline' else [k for k,v in keys.items() if v['pair'] in routes['update_pairs']]
        tested_routes=list(PRIMARY) if phase=='baseline' else ['direct','lookup']
        if phase!='baseline' and any(x[0:2]==(phase,'id-alone') for x in by):tested_routes.append('id-alone')
        expected.update((phase,route,k) for route in tested_routes for k in tested)
    expected.add(('diagnostic','sibling-text',routes['sibling_example_key']))
    assert not (by.keys()-expected),by.keys()-expected
    scored=[]
    for phase,route,k in sorted(expected):
        r=by.get((phase,route,k));key=keys[k];updated=phase in PHASES[1:]
        gold=[key['worker'],key['updated_object'] if updated else key['object']]
        intended_rev,intended_hash=canonical[2 if updated else 1][key['record_id']]
        if r is None or not isinstance(r.get('generated'),str) or r.get('stop') not in ('cap','eog'):
            fields=[None,None];natural=False;correct=False;raw='';stop='missing';semantic=None;reference_ok=False if route=='lookup' else None;tokens_same=False if route=='lookup' else None;attribution='missing-generation';presentation=False
        else:
            raw=r['generated'];stop=r['stop']
            assert stop in ('cap','eog') and len(r['emitted_ids'])<=32
            assert (stop=='eog')==(bool(r['emitted_ids']) and r['emitted_ids'][-1] in END)
            natural=stop=='eog'
            spec=role_spec(key);fields=extracted[identity(raw,spec)]
            semantic=None
            if key['view']=='no_list' and None not in fields:
                c=card(scrub(raw),[key['workers'],key['objects']]);semantic=simple(c)
                if semantic is None:semantic=labels[c['card']]['fields']
            presentation=key['view']!='no_list' or semantic==fields
            correct=natural and fields==gold and presentation
            reference_ok=None;tokens_same=None
            if route=='lookup':
                direct=by.get((phase,'direct',k))
                reference_ok=(r['returned_id']==key['record_id'] and str(r['revision'])==str(intended_rev) and r['source_sha256']==intended_hash)
                tokens_same=direct is not None and all(r.get(x)==direct.get(x) for x in ('prompt_ids','emitted_ids','stop'))
                attribution='routing-or-generation-discrepancy' if not (tokens_same and reference_ok) else 'correct' if correct else 'reader'
            else:attribution='correct' if correct else 'unassisted-reader' if route=='id-alone' else 'reader'
        common=dict(phase=phase,route=route,example_key=k,cohort=key['cohort'],family=key['family'],pair=key['pair'],side=key['side'],view=key['view'],
                    requested_id=key['record_id'],expected_revision=intended_rev,worker=gold[0],object=gold[1],extracted=fields,
                    semantic_no_list=semantic,generated=raw,stop=stop,natural_end=natural,correct=bool(correct),
                    intended_record=reference_ok,direct_tokens_match=tokens_same,attribution=attribution)
        scored.append(common)
    diag=next(r for r in scored if r['route']=='sibling-text')
    peer=next(v for v in keys.values() if v['record_id']==routes['sibling_source_id'])
    sibling_fields=[peer['worker'],peer['object']]
    save(OUT/'sibling-control.json',dict(requested=diag['requested_id'],sibling=peer['record_id'],requested_assignment=[diag['worker'],diag['object']],
        supplied_assignment=sibling_fields,generated=diag['generated'],stop=diag['stop'],follows_requested=diag['correct'],
        follows_supplied=diag['natural_end'] and diag['extracted']==sibling_fields and diag['semantic_no_list']==sibling_fields))
    dump(OUT/'items.jsonl',scored);table(OUT/'per-record.csv',scored)
    pairs=defaultdict(list)
    for v in scored:
        if v['route']!='sibling-text':
            pairs[v['phase'],v['cohort'],v['route'],v['pair'],v['view']].append(v)
    paired=[]
    for (phase,cohort,route,pair,view),members in sorted(pairs.items()):
        assert {v['side'] for v in members}=={'a','b'} and len(members)==2
        a,b=sorted(members,key=lambda v:v['side'])
        paired.append(dict(phase=phase,cohort=cohort,route=route,pair=pair,view=view,
                           a_correct=a['correct'],b_correct=b['correct'],complete=a['correct'] and b['correct']))
    table(OUT/'per-pair.csv',paired)
    aggregate=[]
    groups=sorted({(r['phase'],r['cohort'],r['route']) for r in paired})
    for phase,cohort,route in groups:
        group=[v for v in paired if (v['phase'],v['cohort'],v['route'])==(phase,cohort,route)]
        for view in (*VIEWS,'all'):
            g=[x for x in group if view=='all' or x['view']==view]
            n=sum(int(v['complete']) for v in g)
            aggregate.append(dict(phase=phase,cohort=cohort,route=route,view=view,pair_pass=n,pair_total=len(g),
                                  replies_correct=sum(v['a_correct']+v['b_correct'] for v in g),replies_total=2*len(g)))
    table(OUT/'summary.csv',aggregate)
    arm_totals={p:{r:sum(v['complete'] for v in paired if v['phase']==p and v['cohort']=='fresh' and v['route']==r) for r in ('direct','lookup')} for p in PHASES}
    assert [sum(1 for v in paired if v['phase']==p and v['cohort']=='fresh' and v['route']=='direct') for p in PHASES]==[24,6,6]
    fresh_pass=all(x==24 for x in arm_totals['baseline'].values())
    updated_pass=all(x==6 for p in PHASES[1:] for x in arm_totals[p].values())
    res=dict(fresh_baseline_all=fresh_pass,updates_all=updated_pass,factual_gate=fresh_pass and updated_pass,
             fresh_complete_pairs_by_route=arm_totals,baseline_fresh_denominator_per_arm=24,
             update_fresh_denominator_per_arm_per_phase=6,missing_expected=len(expected-by.keys()),
             reader_errors_on_matched_baseline_fresh_lookup=[r['example_key'] for r in scored if (r['phase'],r['cohort'],r['route'],r['attribution'])==('baseline','fresh','lookup','reader')],
             blind_cards=len(labels),assigned_scoring_rows=len(scored))
    save(OUT/'factual-verdict.json',res)
    print(json.dumps(res))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['blind','evaluate']);{'blind':blind,'evaluate':evaluate}[p.parse_args().phase]()
