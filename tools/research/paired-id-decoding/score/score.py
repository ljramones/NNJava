"""Blind Step 31 extraction, then decode-arm comparison on the frozen Step 33 Bell questions."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from grade import extract
from no_list import card, simple

HERE = Path(__file__).resolve().parent
FREE = HERE.parent / 'free' / 'out'
HEADS = ('parent','kl','preference')
MODES = ('ordinary','same_id','paired')
VIEWS = ('teaching','clear1','clear1_rev','clear2','clear2_rev','no_list')
PRIMARY = VIEWS[:2]
ROLES = [{'role':'worker','choices':['ada','vera']},{'role':'item','choices':['clapper','cradle']}]

def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s]

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p, data):
    p.write_text(json.dumps(data, indent=2,sort_keys=True,ensure_ascii=False)+'\n')

def ledger(p, records):
    p.write_text(''.join(json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n' for x in records))

def spreadsheet(name, records):
    with (HERE/name).open('w',newline='') as fp:
        writer=csv.DictWriter(fp, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)

def extraction_hash(text):
    return hashlib.sha256(json.dumps([text,ROLES],sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:22]

def blind(free):
    # This step sees the response string alone. Quarantine ambiguous assertions independent of template/gain.
    all_text=sorted({x['generated'] for x in rows(free/'answers.jsonl')})
    historical={x['card']:x for x in rows(HERE/'historical-labels.jsonl')}
    extracted={}
    todo={}
    prior={}
    for text in all_text:
        key=extraction_hash(text)
        vals,_=extract(text,ROLES)
        semantic=card(text,[t['choices'] for t in ROLES])
        extracted[key]=dict(blind_id=key,asserted=vals,card=semantic['card'],simple=simple(semantic))
        if all(v is not None for v in vals) and simple(semantic) is None:
            if semantic['card'] in historical:
                prior[semantic['card']]=historical[semantic['card']]
            else:
                todo[semantic['card']]=semantic
    ledger(HERE/'blind-cards.jsonl',[todo[k] for k in sorted(todo)])
    ledger(HERE/'blind-extraction.jsonl',[extracted[k] for k in sorted(extracted)])
    ledger(HERE/'reused-labels.jsonl',[prior[k] for k in sorted(prior)])
    print(f'{len(todo)} new blind cards. {len(prior)} already adjudicated.')

def annotations():
    pending={x['card']:x for x in rows(HERE/'blind-cards.jsonl')}
    human=HERE/'new-labels.jsonl'
    if not pending and not human.exists():human.write_text('')
    labels={r['card']:r for r in rows(human)}
    if labels.keys()!=pending.keys():
        raise ValueError('Complete pending blind semantic cards before unblinding')
    for k,r in labels.items():
        assert r['status'] in ('single','invalid','uncertain') and r['reason']
        if r['status']=='single':
            assert len(r['fields'])==2 and all(a in v['choices'] for a,v in zip(r['fields'],ROLES))
        else:assert r['fields']==[None,None]
    prior={r['card']:r for r in rows(HERE/'reused-labels.jsonl')}
    assert not (labels.keys()&prior.keys())
    return {**labels,**prior}

def first_diff(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return i
    return min(len(a),len(b)) if len(a)!=len(b) else None

def longest_adjacent_repeat(text):
    # Longest immediately repeated surface n-gram, counting even one-word runs.
    words=re.findall(r"[a-z0-9]+",text.casefold())
    for n in range(len(words)//2,0,-1):
        for i in range(len(words)-2*n+1):
            if words[i:i+n]==words[i+n:i+2*n]:
                return ' '.join(words[i:i+n])
    return ''

def repeated_ngrams(text):
    words=re.findall(r"[a-z0-9]+",text.casefold())
    grams=Counter(' '.join(words[i:i+3]) for i in range(len(words)-2))
    return ' | '.join(sorted(k for k,n in grams.items() if n>1))

def evaluate(free):
    labels=annotations()
    hashes={p:sha(HERE/p) for p in ['blind-cards.jsonl','blind-extraction.jsonl','reused-labels.jsonl','new-labels.jsonl','grade.py','no_list.py']}
    freeze=HERE/'blind-freeze.json'
    if freeze.exists():assert read(freeze)==hashes
    else:write(freeze,hashes)
    bytext={r['blind_id']:r for r in rows(HERE/'blind-extraction.jsonl')}
    byid={r['id']:r for r in rows(HERE/'keys.jsonl')}
    assert len(byid)==12
    answers={(r['head'],r['mode'],r['id']):r for r in rows(free/'answers.jsonl')}
    assert len(rows(free/'answers.jsonl'))==len(answers)==108
    positions={(r['head'],r['mode'],r['id'],r['pos']):r for r in rows(free/'positions.jsonl')}
    assert len(positions)==len(rows(free/'positions.jsonl'))
    ref=read(HERE/'reference.json')
    old={(r['arm'],r['id']):r for r in ref['answers']}
    oldpos={(r['arm'],r['id'],r['pos']):r for r in ref['positions']}
    scores=[];pairs=[];aggregate=[];counts=Counter()
    for h in HEADS:
        for mode in MODES:
            group=[]
            for wording in VIEWS:
                paired=[]
                for side in ('a','b'):
                    id=f'bell-{side}-{wording}'
                    a=answers[h,mode,id]
                    key=byid[id];text=a['generated'];ids=a['emitted_ids']
                    assert a['wording']==wording and a['side']==side and a['gain']==(1 if mode=='ordinary' else 5)
                    assert a['stop'] in ('cap','eog') and 0<len(ids)<=32 and (a['stop']=='eog' or len(ids)==32)
                    assert [dict(role=f['role'],choices=sorted(f['choices'])) for f in key['fields']]==ROLES
                    x=bytext[extraction_hash(text)]
                    worker,obj=x['asserted'];asserted=x['asserted']
                    gold=[f['answer'] for f in key['fields']]
                    strict=(asserted==gold)
                    sem=None
                    if wording=='no_list' and all(v is not None for v in asserted):
                        sem=x['simple'] if x['simple'] is not None else labels[x['card']]['fields']
                    correct=strict and (wording!='no_list' or sem==gold)
                    target=old[h,id]
                    tokens=target['emitted_ids']
                    reference=answers[h,'ordinary',id]
                    controls=(mode in ('ordinary','same_id'))
                    assert all(positions[h,mode,id,i]['token']==token for i,token in enumerate(ids))
                    if controls:
                        assert (text,ids,a['stop'],correct)==(target['generated'],tokens,target['stop'],target['prior_qualified_score'])
                        for i,pos in enumerate(ids):
                            actual=positions[h,mode,id,i]
                            native=oldpos[h,id,i]
                            assert actual['base_sha256']==native['base_sha256'] and actual['adapted_sha256']==native['student_sha256'] and actual['token']==native['token']
                            counts[mode+'_archived_position_matches']+=1
                        counts[mode+'_answer_checks']+=1
                    diff=first_diff(ids,reference['emitted_ids'])
                    def piece(chosen,i):
                        return positions[h,chosen,id,i]['token_piece'] if i is not None and i<len(answers[h,chosen,id]['emitted_ids']) else ''
                    unknown=[key['case_id'],byid[f'bell-{"a" if side=="b" else "b"}-{wording}']['case_id']]
                    echoed=[name for name in unknown if name.casefold() in text.casefold()]
                    r=dict(head=h,mode=mode,gain=a['gain'],wording=wording,primary=wording in PRIMARY,side=side,case_id=key['case_id'],
                           generated=text,asserted_worker=worker,asserted_object=obj,gold_worker=gold[0],gold_object=gold[1],worker_correct=worker==gold[0],
                           object_correct=obj==gold[1],worker_status='correct' if worker==gold[0] else 'wrong' if worker else 'missing_or_ambiguous',
                           object_status='correct' if obj==gold[1] else 'wrong' if obj else 'missing_or_ambiguous',complete_assignment=correct,
                           stop=a['stop'],emitted_tokens=len(ids),emitted_ids=' '.join(map(str,ids)),first_divergence_index_zero_based=diff,
                           ordinary_piece_at_divergence=piece('ordinary',diff),actual_piece_at_divergence=piece(mode,diff),echoed_ids=' '.join(echoed),
                           longest_adjacent_repeated_phrase=longest_adjacent_repeat(text),repeated_word_trigrams=repeated_ngrams(text),
                           target_forwards=a['target_forwards'],comparison_forwards=a['other_forwards'],elapsed_ns=a['elapsed_ns'])
                    scores.append(r);paired.append(r)
                aa,bb=paired
                p=dict(head=h,mode=mode,gain=a['gain'],wording=wording,primary=wording in PRIMARY,a_answer=aa['generated'],a_correct=aa['complete_assignment'],
                       a_stop=aa['stop'],a_first_divergence=aa['first_divergence_index_zero_based'],b_answer=bb['generated'],b_correct=bb['complete_assignment'],
                       b_stop=bb['stop'],b_first_divergence=bb['first_divergence_index_zero_based'],both_correct=aa['complete_assignment'] and bb['complete_assignment'])
                pairs.append(p);group.append(p)
            agg=dict(head=h,mode=mode,primary_pairs=sum(v['primary'] and v['both_correct'] for v in group),primary_individual=sum(int(v['a_correct'])+int(v['b_correct']) for v in group if v['primary']),
                     all_six_pairs=sum(v['both_correct'] for v in group),all_12_individual=sum(int(v['a_correct'])+int(v['b_correct']) for v in group),
                     successful_on_both_primary=all(v['both_correct'] for v in group if v['primary']))
            selected=[r for r in scores if r['head']==h and r['mode']==mode]
            agg.update(caps=sum(r['stop']=='cap' for r in selected),changed_free_sequences=sum(r['first_divergence_index_zero_based'] is not None for r in selected),wrong_workers=sum(r['worker_status']=='wrong' for r in selected),
                       missing_or_ambiguous_workers=sum(r['worker_status']=='missing_or_ambiguous' for r in selected),wrong_objects=sum(r['object_status']=='wrong' for r in selected),
                       missing_or_ambiguous_objects=sum(r['object_status']=='missing_or_ambiguous' for r in selected),echoed_ids_in_replies=sum(bool(r['echoed_ids']) for r in selected),
                       adjacent_repeated_phrase_replies=sum(bool(r['longest_adjacent_repeated_phrase']) for r in selected),repeated_word_trigram_replies=sum(bool(r['repeated_word_trigrams']) for r in selected),
                       target_forwards=sum(r['target_forwards'] for r in selected),comparison_forwards=sum(r['comparison_forwards'] for r in selected),sum_response_seconds=sum(r['elapsed_ns'] for r in selected)/1e9)
            aggregate.append(agg)
    assert len(oldpos)==counts['ordinary_archived_position_matches']==counts['same_id_archived_position_matches']
    assert len(positions)==sum(len(r['emitted_ids']) for r in answers.values())
    choices={r['head']:r for r in aggregate if r['mode']=='paired'}
    spreadsheet('free-answers.csv',scores);spreadsheet('paired-answers.csv',pairs);spreadsheet('outcomes.csv',aggregate)
    write(HERE/'verdict.json',dict(preference_primary_pass=choices['preference']['successful_on_both_primary'],
             kl_primary_pass=choices['kl']['successful_on_both_primary'],parent_primary_pass=choices['parent']['successful_on_both_primary'],
             primary=['teaching','clear1'],score='both IDs, freely generated, strict worker and object',independent_document_pairs=1,control_checks=counts,
             free_responses=len(answers),free_positions=len(positions),new_blind_adjudications=len(rows(HERE/'new-labels.jsonl')),reused_blind_adjudications=len(rows(HERE/'reused-labels.jsonl'))))
    print((HERE/'verdict.json').read_text())
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['blind','evaluate']);parser.add_argument('--free',type=Path,default=FREE)
    args=parser.parse_args()
    (blind if args.stage=='blind' else evaluate)(args.free)
