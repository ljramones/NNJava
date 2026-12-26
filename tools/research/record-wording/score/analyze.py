"""Join the already frozen blind assertions to labels; regenerate Step 30 readouts."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from blind import ARMS, SCHEDULES, TEMPLATES, panel, prepare, read_rows, redact, strict, write_rows

def save(path,value):
    path.write_text(json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2)+'\n')
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def unique_key(rows,fn):
    keyed={fn(r):r for r in rows}
    if len(keyed)!=len(rows):raise ValueError('Duplicate ledger key')
    return keyed
def scenarios(a,b):
    return {'solved_both':sorted(a&b),'gains':sorted(b-a),'losses':sorted(a-b),'failed_both':sorted({'p1','p2','p3','p4'}-a-b)}
def analyze(root,out):
    cards,ledger=panel(root)
    card_table={r['blind_id']:r for r in cards}
    recorded=read_rows(out/'cards.jsonl')
    assert cards==recorded
    strict_blind={r['blind_id']:r for r in read_rows(out/'strict-blind.jsonl')}
    annotations=root/'score/annotations.jsonl'
    annotations_freeze=json.loads((root/'score/annotations-freeze.json').read_text())
    assert annotations_freeze['annotations_sha256']==sha(annotations)
    assert annotations_freeze['cards_sha256']==sha(out/'cards.jsonl')
    assert annotations_freeze['strict_blind_sha256']==sha(out/'strict-blind.jsonl')
    interpretation=unique_key(read_rows(annotations),lambda a:a['blind_id'])
    assert strict_blind.keys()==interpretation.keys()==card_table.keys()
    items=[]
    for raw,inp,key,bid in ledger:
        card=card_table[bid]
        fields=[f['choices'] for f in key['fields']]
        original=strict(raw['generated'],fields)
        assert original=={k:v for k,v in strict_blind[bid].items() if k!='blind_id'}
        values=original['asserted_fields'];mentions=original['mentions'];truth=[f['answer'] for f in key['fields']]
        worker,item=[left==right for left,right in zip(values,truth)]
        ann=interpretation[bid]
        relations=[tuple(z) for z in ann['relations']]
        assert len(set(relations))==len(relations)
        assert all(w in card['workers'] and i in card['objects'] for w,i in relations)
        cls=ann['classification']
        assert cls in ('none','single','multiple','indeterminate')
        assert (cls=='multiple') == (len(relations)>=2)
        assert (cls=='single') == (len(relations)==1)
        assert raw['stop'] in ('eog','cap') and len(raw['emitted_ids'])<=32
        items.append(dict(id=inp['id'],arm=raw['arm'],pair=inp['pair'],side=inp['side'],case_id=inp['case_id'],
            template=inp['template'],blind_id=bid,generated=raw['generated'],gold=truth,strict_fields=values,
            worker_correct=worker,object_correct=item,correct=worker and item,
            first_error='worker' if not worker else 'object' if not item else None,
            mentions=mentions,mentions_all_four=list(map(len,mentions))==[2,2],semantic_class=cls,
            explicit_relations=relations,annotation_note=ann.get('note',''),stop=raw['stop'],emitted_tokens=len(raw['emitted_ids'])))
    idx=unique_key(items,lambda r:(r['arm'],r['template'],r['pair'],r['side']))
    arms=ARMS;docs=('p1','p2','p3','p4')
    ordered=[idx[a,t,p,s] for a in arms for t in TEMPLATES for p in docs for s in ('a','b')]
    write_rows(out/'items.jsonl',ordered)
    pairs=[];totals=[];wins={}
    for a in arms:
        for t in TEMPLATES:
            current=[]
            for p in docs:
                x,y=[idx[a,t,p,side] for side in ('a','b')]
                ids={x['case_id'],y['case_id']}
                row={'arm':a,'template':t,'pair':p,'both_correct':x['correct'] and y['correct'],
                     'worker_pair':x['worker_correct'] and y['worker_correct'],'object_pair':x['object_correct'] and y['object_correct'],
                     'identical_masked_text':redact(x['generated'],ids)==redact(y['generated'],ids),
                     'same_strict_object':x['strict_fields'][1] is not None and x['strict_fields'][1]==y['strict_fields'][1],
                     'both_single':all(z['semantic_class']=='single' for z in (x,y)),
                     'same_single_asserted_object':x['semantic_class']=='single' and y['semantic_class']=='single'
                          and x['explicit_relations'][0][1]==y['explicit_relations'][0][1]}
                for side,z in [('a',x),('b',y)]:
                    row[side]={k:z[k] for k in ('case_id','generated','correct','worker_correct','object_correct',
                                                       'first_error','mentions','explicit_relations','semantic_class','gold','stop')}
                pairs.append(row);current.append(row)
            cell=[idx[a,t,p,s] for p in docs for s in ('a','b')]
            labels=Counter(x['semantic_class'] for x in cell)
            solved={r['pair'] for r in current if r['both_correct']};wins[a,t]=solved
            totals.append(dict(arm=a,template=t,n_docs=len(current),n_items=len(cell),solved=sorted(solved),
                   complete_pairs=len(solved),correct_items=sum(r['correct'] for r in cell),
                   worker_correct=sum(r['worker_correct'] for r in cell),object_correct=sum(r['object_correct'] for r in cell),
                   capped=sum(r['stop']=='cap' for r in cell),mentions_all_four=sum(r['mentions_all_four'] for r in cell),
                   identical_text_pairs=sum(r['identical_masked_text'] for r in current),same_object_pairs=sum(r['same_strict_object'] for r in current),
                   same_single_object_pairs=sum(r['same_single_asserted_object'] for r in current),
                   single=labels['single'],multiple=labels['multiple'],none=labels['none'],indeterminate=labels['indeterminate']))
    write_rows(out/'pairs.jsonl',pairs);write_rows(out/'cells.jsonl',totals)
    with (out/'cells.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=totals[0].keys());writer.writeheader()
        writer.writerows([dict(x,solved=' '.join(x['solved'])) for x in totals])
    trans=[]
    for a in arms:
        for t0,t1 in [('teach','original'),*[('original',t) for t in TEMPLATES[2:]],('minimal','minimal_rev'),('independent','independent_rev'),('minimal','independent'),('minimal_rev','independent_rev')]:
            trans.append(dict(type='template',arm_from=a,arm_to=a,from_template=t0,to_template=t1,**scenarios(wins[a,t0],wins[a,t1])))
    for a in SCHEDULES[1:]:
        for t in TEMPLATES:
            trans.append(dict(type='matched_parent',arm_from='parent',arm_to=a,from_template=t,to_template=t,**scenarios(wins['parent',t],wins[a,t])))
    write_rows(out/'transitions.jsonl',trans)
    compare={}
    for a in SCHEDULES[1:]:
        cases={}
        for p in docs:
            passed=[t for t in TEMPLATES[2:] if p in wins[a,t]]
            parent=[t for t in TEMPLATES[2:] if p in wins['parent',t]]
            cases[p]=dict(clear_passes=passed,matched_parent_passes=parent,advantage_cells=[t for t in passed if t not in parent],
                robust_parent_exclusive_recovery=len(passed)==4 and not parent and p not in wins[a,'original'])
        compare[a]=cases
    choice=compare['joint-BA']
    result=dict(primary='joint-BA',independent_unit='four documents',robust_primary_recovered=[p for p,r in choice.items() if r['robust_parent_exclusive_recovery']],
                secondary_evidence=compare,
                capped_count=sum(r['stop']=='cap' for r in ordered),item_count=len(ordered),pair_conditions=len(pairs),
                cards=len(cards),teacher_pair_successes={t:sorted(wins['teacher',t]) for t in TEMPLATES})
    save(out/'decision.json',result)
    print('Read-only scoring verified:',len(ordered),'generations;',len(pairs),'pair conditions;',
          len(cards),'distinct blind cards; robust jointly trained B/A cases:',result['robust_primary_recovered'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--out',type=Path);a=p.parse_args()
    out=a.out or a.root/'score/results';prepare(a.root,out);analyze(a.root,out)
