"""Step 31 witnessed free generations, fixed scoring and separately labeled diagnostics."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import sys
from grade import extract
from no_list import card, simple

ROOT=Path(__file__).resolve().parents[1]
PAIRS=tuple(f'p{i}' for i in range(1,9))
VIEWS=('teaching','clear1','clear1_rev','clear2','clear2_rev','no_list')
PRIMARY=VIEWS[1:5]
ARM_ORDERS=[('parent','common'),('teacher','common')]+[(a,o) for a in ('kl','preference') for o in ('AB','BA')]
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def write(p,o):p.write_text(json.dumps(o,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
def lines(p,rs):p.write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rs))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def closed_ledger(root,pairs):
    ledger=[];seen=set()
    for pair in pairs:
        directory=root/'runs'/f'{pair}-cold'
        if not (directory/'complete.json').is_file(): raise FileNotFoundError(f'Cold package pending {pair}')
        keys={r['id']:r for r in rows(root/'data'/pair/'eval-keys.jsonl')};assert len(keys)==18
        for src in ['answers.jsonl','budget-answers.jsonl']:
            path=directory/src
            if not path.is_file():
                if src=='answers.jsonl':raise FileNotFoundError(path)
                continue
            for r in rows(path):
                k=keys[r['id']]
                if (r['arm'],r['order']) not in ARM_ORDERS:raise ValueError([r['arm'],r['order']])
                key=(pair,src,r['id'],r['arm'],r['order'],r['step'])
                assert key not in seen,key
                seen.add(key)
                assert 1<=len(r['emitted_ids'])<=32 and r['stop'] in ('eog','cap')
                assert r['stop']=='eog' or len(r['emitted_ids'])==32
                ledger.append((src,pair,k,r))
    return ledger
def roles(k):
    return [dict(role=f['role'],choices=sorted(f['choices'])) for f in k['fields']]
def blind_id(text,tags):
    return hashlib.sha256(json.dumps([text,tags],sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:22]
def prepare(root,out,pairs):
    out.mkdir(parents=True,exist_ok=True)
    candidates={};specs={};reviews={}
    for _,_,k,r in closed_ledger(root,pairs):
        tags=roles(k);bid=blind_id(r['generated'],tags)
        if bid not in specs:
            vals,_=extract(r['generated'],tags)
            specs[bid]=dict(blind_id=bid,text=r['generated'],roles=tags,extracted=vals)
        if k['format']=='two':
            c=card(r['generated'],[t['choices'] for t in tags])
            candidates[c['card']]=c
            vals=specs[bid]['extracted']
            if all(v is not None for v in vals) and simple(c) is None:
                reviews[c['card']]=c
    lines(out/'blind-extraction.jsonl',[specs[i] for i in sorted(specs)])
    lines(out/'blind-cards.jsonl',[candidates[i] for i in sorted(candidates)])
    lines(out/'blind-manual-cards.jsonl',[reviews[i] for i in sorted(reviews)])
    return reviews
def approved(root,out,pairs,do_freeze=False):
    cards={r['card']:r for r in rows(out/'blind-manual-cards.jsonl')}
    annotation=out/'manual-annotations.jsonl'
    if not cards:
        if not annotation.is_file() and do_freeze:lines(annotation,[])
    if not annotation.is_file():raise ValueError(f'{len(cards)} blind cards require individual review.')
    labels={r['card']:r for r in rows(annotation)}
    assert labels.keys()==cards.keys()
    for i,row in labels.items():
        assert row['status'] in ('single','invalid','uncertain')
        vals=row['fields']
        if row['status']=='single':
            assert len(vals)==2 and vals[0] in cards[i]['known_workers'] and vals[1] in cards[i]['known_objects']
        else:assert vals==[None,None]
        assert row.get('reason')
    hashes=dict(cards_sha256=digest(out/'blind-manual-cards.jsonl'),annotation_sha256=digest(annotation))
    path=out/'manual-freeze.json'
    if do_freeze:
        if path.exists():assert read(path)==hashes
        else:write(path,hashes)
    else:assert read(path)==hashes
    return labels
def labeled(root,out,pairs):
    strict={r['blind_id']:r for r in rows(out/'blind-extraction.jsonl')}
    labels=approved(root,out,pairs)
    result=[]
    for src,pair,k,r in closed_ledger(root,pairs):
        fields=roles(k);s=strict[blind_id(r['generated'],fields)]['extracted']
        gold=[f['answer'] for f in k['fields']]
        primary=[a==b for a,b in zip(s,gold)]
        no_pass=None
        if k['template']=='no_list':
            no_pass=False
            if all(v is not None for v in s):
                c=card(r['generated'],[f['choices'] for f in fields])
                unique=simple(c)
                if unique is None:unique=labels[c['card']]['fields']
                no_pass=all(primary) and unique==gold
        result.append(dict(sample='budget' if src.startswith('budget') else 'standard',pair=pair,id=r['id'],case_id=k['case_id'],side=k['side'],
                        template=k['template'],arm=r['arm'],order=r['order'],step=r['step'],generated=r['generated'],emitted_ids=r['emitted_ids'],
                        stop=r['stop'],blind_id=blind_id(r['generated'],fields),asserted=s,gold=gold,field_correct=primary,strict_correct=all(primary),
                        no_list_valid=no_pass,correct=all(primary) if no_pass is None else no_pass))
    return result

def summarize_group(gr):
    by_view=defaultdict(list)
    for z in gr:by_view[z['template']].append(z)
    result={};fail_rows=[]
    for t in VIEWS:
        part=sorted(by_view[t],key=lambda x:x['side'])
        assert [r['side'] for r in part]==['a','b'],(t,len(part))
        result[t]=dict(complete=all(x['correct'] for x in part),correct=sum(x['correct'] for x in part),
                      worker_correct=sum(x['field_correct'][0] for x in part),object_correct=sum(x['field_correct'][1] for x in part),
                      same_unique_object=part[0]['asserted'][1] is not None and part[0]['asserted'][1]==part[1]['asserted'][1],
                      stopped=sum(x['stop']=='eog' for x in part),answers={x['side']:x['generated'] for x in part},
                      correct_by_id={x['side']:x['correct'] for x in part})
        if t in PRIMARY:
            fail_rows.extend([r['id'] for r in part if not r['correct']])
    ret=by_view['retention']
    assert len(ret) in (0,6)
    return dict(views=result,passed=not fail_rows,failed_primary_ids=fail_rows,retention={r['id']:r['correct'] for r in ret},capped=sum(r['stop']=='cap' for r in gr))

def summary(root,out,pairs):
    items=labeled(root,out,pairs);lines(out/'items.jsonl',items)
    groups=defaultdict(list)
    for r in items:groups[r['sample'],r['pair'],r['arm'],r['order'],r['step']].append(r)
    states={k:summarize_group(v) for k,v in groups.items()}
    docs=[dict(sample=sample,pair=p,arm=a,order=o,step=k,**v) for (sample,p,a,o,k),v in sorted(states.items())]
    lines(out/'document-results.jsonl',docs)
    def peers(x,mode):
        if mode=='budget':
            vals=[(k,v) for (s,p,a,o,k),v in states.items() if (s,p,a,o)==('budget',x['pair'],'kl',x['order'])]
            if len(vals)==1:return vals[0]
        return 96,states['standard',x['pair'],'kl',x['order'],96]
    def compare(a,b,p):
        return dict(pair=p,document_delta=int(a['passed'])-int(b['passed']),candidate_pass=a['passed'],baseline_pass=b['passed'],
          unrelated_lost=sorted(k for k,v in b['retention'].items() if v and not a['retention'][k]),
          unrelated_gained=sorted(k for k,v in b['retention'].items() if not v and a['retention'][k]),
          regressions=[t+'-'+i for t in VIEWS for i in 'ab' if b['views'][t]['correct_by_id'][i] and not a['views'][t]['correct_by_id'][i]],
          rescues=[t+'-'+i for t in VIEWS for i in 'ab' if a['views'][t]['correct_by_id'][i] and not b['views'][t]['correct_by_id'][i]])
    ledger=[]
    for x in docs:
        if x['arm']!='preference':continue
        mode=x['sample'];p=x['pair'];o=x['order']
        if mode=='standard':
            k=x['step'];op=states['standard',p,'kl',o,k]
        else:k,op=peers(x,mode)
        ledger.append(dict(sample=mode,order=o,step=x['step'],kl_step=k,**compare(x,op,p)))
    lines(out/'changes.jsonl',ledger)
    curves=[]
    for (arm,order) in ARM_ORDERS:
        sampled=[x for x in docs if x['sample']=='standard' and x['arm']==arm and x['order']==order]
        for step in sorted({x['step'] for x in sampled}):
            cohort=[x for x in sampled if x['step']==step];assert len(cohort)==len(pairs),(arm,order,step)
            a=dict(arm=arm,order=order,step=step,solved=[x['pair'] for x in cohort if x['passed']],document_count=len(cohort),views={},retention_correct=sum(sum(x['retention'].values()) for x in cohort),capped=sum(x['capped'] for x in cohort))
            for t in VIEWS:
                a['views'][t]=dict(solved=[x['pair'] for x in cohort if x['views'][t]['complete']],
                    **{m:sum(x['views'][t][m] for x in cohort) for m in ['correct','worker_correct','object_correct','same_unique_object','stopped']})
            curves.append(a)
    write(out/'curves.json',curves)
    # Preserve a common measured-work readout, using standard finals in unaffected documents.
    budgets=[]
    for order in ('AB','BA'):
        contrasts=[]
        for p in pairs:
            opt=[q for q in ledger if q['sample']=='budget' and q['pair']==p and q['order']==order]
            fallback=[q for q in ledger if q['sample']=='standard' and q['pair']==p and q['order']==order and q['step']==96]
            assert len(opt)<=1 and len(fallback)==1
            contrasts.append((opt or fallback)[0])
        budgets.append(dict(order=order,common_budget_affected=[p['pair'] for p in contrasts if p['sample']=='budget'],
                  candidate=[p['pair'] for p in contrasts if p['candidate_pass']],baseline=[p['pair'] for p in contrasts if p['baseline_pass']],
                  net=sum(p['document_delta'] for p in contrasts),documents=contrasts))
    write(out/'common-budget.json',budgets)
    parent_losses=[]
    for row in docs:
        if row['sample']!='standard' or row['arm'] in ('teacher','parent'):continue
        z=states['standard',row['pair'],'parent','common',0]
        parent_losses.append(dict(pair=row['pair'],arm=row['arm'],order=row['order'],step=row['step'],**{
                'lost_unrelated_from_parent':sorted(k for k,v in z['retention'].items() if v and not row['retention'][k]),
                'gained_unrelated_from_parent':sorted(k for k,v in z['retention'].items() if not v and row['retention'][k])}))
    write(out/'parent-retention.json',parent_losses)
    def gate(o):
        z=[x for x in ledger if x['order']==o and x['sample']=='standard' and x['step']==96];assert len(z)==len(pairs)
        candidate=[x['pair'] for x in z if x['candidate_pass']];baseline=[x['pair'] for x in z if x['baseline_pass']]
        net=len(candidate)-len(baseline);lost=[(x['pair'],k) for x in z for k in x['unrelated_lost']]
        return dict(candidate=candidate,baseline=baseline,net=net,documents_gained=sorted(set(candidate)-set(baseline)),
                    documents_lost=sorted(set(baseline)-set(candidate)),unrelated_losses=lost,pass_gate=len(pairs)==8 and len(candidate)>=4 and net>=2 and not lost)
    orders={o:gate(o) for o in ('AB','BA')}
    decision=dict(scope="bell-development-only" if pairs==("bell",) else "eight-fresh-documents",n_independent=len(pairs),orders=orders,advance_to_independent_confirmation=all(v['pass_gate'] for v in orders.values()),
        collective_unit='each document is required to pass both sibling IDs under each of both unseen clear templates and both list orders.')
    write(out/'decision.json',decision);print(json.dumps(decision))
    return decision
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','freeze-labels','score']);ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--out',type=Path)
    ap.add_argument('--bell-only',action='store_true');args=ap.parse_args();pairs=('bell',) if args.bell_only else PAIRS
    out=args.out or args.root/'score'/('results-bell' if args.bell_only else 'results')
    if args.action=='prepare':print('Blinded cards requiring review:',len(prepare(args.root,out,pairs)))
    elif args.action=='freeze-labels':approved(args.root,out,pairs,True)
    else:summary(args.root,out,pairs)
