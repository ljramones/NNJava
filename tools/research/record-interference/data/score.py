"""Score closed-book answers from the Step 29 cold restarts. Never open a model."""
import argparse
from collections import defaultdict, Counter
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
from grade import extract

DATA=Path(__file__).resolve().parent
RUNS=DATA.parent/'runs'
ORDERS=('AB','BA')
SCHEDULES=('alternating','joint')
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def lines(p,items):p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tag(pair,a):
    raw=json.dumps([pair,a['schedule'],a['order'],a['step'],a['id']],separators=(',',':')).encode()
    return hashlib.sha256(b'step29-blind-v1:'+raw).hexdigest()[:24]
def qtile(x,p):
    a=sorted(x);f=(len(a)-1)*p;i=int(f)
    return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(f-i)
def exact(v):
    if not v:return {}
    obs=abs(sum(v));null=[sum(d*s for d,s in zip(v,signs)) for signs in product([-1,1], repeat=len(v))]
    boots=[mean(r) for r in product(v,repeat=len(v))]
    return dict(independent_units=len(v),mean=mean(v),document_effects=v,exact_two_sided_p=sum(abs(n)>=obs-1e-12 for n in null)/len(null),
                n_permutations=len(null),exact_empirical_bootstrap_interval_95=[qtile(boots,.025),qtile(boots,.975)],resamples=len(boots),
                leave_one_out=[mean(v[:n]+v[n+1:]) for n in range(len(v))] if len(v)>1 else [])
def bind(values,spec,raw):
    gold=[f['answer'] for f in spec['fields']]
    flags=[x==y for x,y in zip(values['values'],gold)]
    return dict(id=raw['id'],case_id=spec['case_id'],side=spec['side'],family=spec['family'],view=spec['view'],task=spec['task'],generated=raw['generated'],
                asserted=values['values'],expected=gold,field_correct=flags,correct=all(flags),natural_eog=raw['stop']=='eog',
                first_wrong_field=next((f['role'] for f,ok in zip(spec['fields'],flags) if not ok),None),
                requested_order=(len(values['offsets'])==2 and all(v is not None for v in values['offsets']) and values['offsets'][0]<values['offsets'][1]) if len(flags)==2 else None)
def compare(rowsA,rowsB):
    a={r['id']:r for r in rowsA};b={r['id']:r for r in rowsB}
    assert a.keys()==b.keys()
    gains=[];losses=[];unchanged=[]
    for i in a:
        if a[i]['correct'] and not b[i]['correct']:gains.append(i)
        elif b[i]['correct'] and not a[i]['correct']:losses.append(i)
        else:unchanged.append(i)
    return dict(gains=gains,losses=losses,unchanged=len(unchanged))
def summarize(group):
    d={}
    for view in ('teach','test'):
        x=sorted([r for r in group if r['task']=='two' and r['view']==view],key=lambda r:r['side'])
        assert len(x)==2 and [r['side'] for r in x]==['a','b']
        d[view]=dict(complete=all(r['correct'] for r in x),worker_pair=all(r['field_correct'][0] for r in x),object_pair=all(r['field_correct'][1] for r in x),
                     worker_correct=sum(r['field_correct'][0] for r in x),object_correct=sum(r['field_correct'][1] for r in x),complete_items=sum(r['correct'] for r in x),
                     worker_right_object_wrong=sum(r['field_correct']==[True,False] for r in x),eog=sum(r['natural_eog'] for r in x),
                     prescribed_role_order=sum(r['requested_order'] for r in x),side_a=x[0]['correct'],side_b=x[1]['correct'])
    y=[r for r in group if r['task']=='retention'];assert len(y)==6
    d['retention']=dict(correct=sum(r['correct'] for r in y),eog=sum(r['natural_eog'] for r in y),losses_in_this_arm=[r['id'] for r in y if not r['correct']])
    return d
def fetch(mode,pair_names):
    packages={};digests={}
    for p in pair_names:
        d=RUNS/f'{p}-{mode}-cold'; path=d/'answers.jsonl'
        assert (d/'complete.json').is_file(),f'{d.name} incomplete'
        panel=rows(DATA/p/'eval-keys.jsonl');key={r['id']:r for r in panel}
        raw=rows(path);pred={}
        for a in raw:
            k=(a['schedule'],a['order'],a['step'],a['id'])
            assert k not in pred and a['id'] in key
            pred[k]=a
        assert len(pred)==len(key)*9,(p,len(pred))
        digests[p]=sha(path);packages[p]=(key,list(pred.values()))
    return packages,digests
def score(mode,bell_only=False):
    pair_names=['bell'] if bell_only else ['bell','p1','p2','p3','p4']
    packages,digests=fetch(mode,pair_names)
    out=DATA/'results'/mode;out.mkdir(parents=True,exist_ok=True)
    opaque={};link={};assertions={}
    for p,(key,raws) in packages.items():
        for a in raws:
            ident=tag(p,a);assert ident not in link
            link[ident]=(p,a)
            spec=[dict(role=f['role'],choices=f['choices']) for f in key[a['id']]['fields']]
            opaque[ident]=(a['generated'],spec)
    for ident,(txt,spec) in sorted(opaque.items()):
        values,offsets=extract(txt,spec)
        assertions[ident]=dict(token=ident,values=values,offsets=offsets)
    lines(out/'blind-assertions.jsonl',list(assertions.values()))
    save(out/'blind-freeze.json',dict(input_sha256=digests,outputs=len(assertions),assertion_sha256=sha(out/'blind-assertions.jsonl'),scorer_sha256=sha(DATA/'grade.py'),method='Semantic extraction received only text, role vocabularies and neutral IDs. Frozen assertions joined to keys and arm mapping below.'))
    flat=[];groups=defaultdict(list)
    for ident,(p,a) in link.items():
        r=bind(assertions[ident],packages[p][0][a['id']],a)
        which=(p,a['schedule'],a['order'],a['step'])
        r.update(pair=p,schedule=a['schedule'],order=a['order'],step=a['step'],neutral_id=ident)
        groups[which].append(r);flat.append(r)
    auc={k:summarize(v) for k,v in groups.items()}
    compact=[]
    for (p,s,o,k),summary in auc.items():
        parent=groups[p,'start','common',0];x=groups[p,s,o,k]
        delta={}
        for cat,sel in [('retention',lambda r:r['task']=='retention'),('teach',lambda r:r['task']=='two' and r['view']=='teach'),('test',lambda r:r['task']=='two' and r['view']=='test')]:
            delta[cat]=compare([r for r in x if sel(r)],[r for r in parent if sel(r)])
        compact.append(dict(pair=p,schedule=s,order=o,step=k,summary=summary,vs_parent=delta))
    lines(out/'items.jsonl',flat);lines(out/'pairs.jsonl',compact);save(out/'scores.json',compact)
    contrasts={};fresh=[p for p in pair_names if p!='bell']
    for step in (48,96):
        for view in ('teach','test'):
            doc_delta=[];order_counts={};document_detail={}
            for o in ORDERS:
                ct={}
                for s in SCHEDULES:
                    ct[s]=sum(auc[p,s,o,step][view]['complete'] for p in fresh)
                order_counts[o]=ct
            for p in fresh:
                ds=[int(auc[p,'joint',o,step][view]['complete'])-int(auc[p,'alternating',o,step][view]['complete']) for o in ORDERS]
                doc_delta.append(mean(ds));document_detail[p]=dict(zip(ORDERS,ds))
            contrasts[f'{view}-{step}']=dict(order_pair_counts=order_counts,per_order_by_document=document_detail,paired_stats=exact(doc_delta))
    save(out/'contrasts.json',contrasts)
    wb=[]
    for p in pair_names:
        for o in ORDERS:
            for s in SCHEDULES:
                curve=[]
                for k in (0,48,96):
                    w=auc[(p,s,o,k) if k else (p,'start','common',0)]
                    curve.append(dict(step=k,loss_positions=k*12,**w))
                wb.append(dict(pair=p,order=o,schedule=s,earliest_observed_heldout_pair_updates=next((c['step'] for c in curve if c['test']['complete']),None),checkpoints=curve))
    save(out/'workbook.json',wb)
    def did(p,s,o,view):return auc[p,s,o,96][view]['complete']
    net=lambda view:sum(int(did(p,'joint',o,view))-int(did(p,'alternating',o,view)) for p in fresh for o in ORDERS)
    both=lambda p,s,view:all(did(p,s,o,view) for o in ORDERS)
    rescued_both=lambda p,view:all(did(p,'joint',o,view) and not did(p,'alternating',o,view) for o in ORDERS)
    joint_both=[p for p in fresh if both(p,'joint','test')]
    retained_margin=True
    for p in joint_both:
        for o in ORDERS:
            j=groups[p,'joint',o,96];a=groups[p,'alternating',o,96]
            losses=compare([r for r in j if r['task']=='retention'],[r for r in a if r['task']=='retention'])['losses']
            retained_margin&=len(losses)<=1
    teach_held_gap=[dict(pair=p,schedule=s,order=o) for p in pair_names for s in SCHEDULES for o in ORDERS if did(p,s,o,'teach') and not did(p,s,o,'test')]
    fresh_gate=net('test')>0 or (net('test')>=0 and any(rescued_both(p,'teach') for p in fresh))
    bell_gate=any(rescued_both('bell',view) for view in ('teach','test'))
    more_all_orders=all(sum(int(did(p,'joint',o,'test'))-int(did(p,'alternating',o,'test')) for p in fresh)>0 for o in ORDERS)
    decision=dict(mode=mode,fresh_pairs=len(fresh),heldout_final_net_joint_minus_alternating_over_orders=net('test'),teach_final_net_joint_minus_alternating_over_orders=net('teach'),
                  trigger_live_fresh=bool(mode=='fixed' and fresh_gate),trigger_live_bell_only=bool(mode=='fixed' and bell_gate and not fresh_gate),
                  trigger_representation=bool(teach_held_gap),teaching_pass_heldout_failure=teach_held_gap,
                  joint_heldout_complete_in_both_orders=joint_both,joint_improves_each_order=more_all_orders,retention_margin_met=bool(retained_margin),
                  behavioral_qualification_this_mode=bool(len(joint_both)>=3 and more_all_orders and retained_margin),
                  provisionally_retain_joint=False,decision_scope='Final retention also requires fixed + live evidence, actual matched budgets and predeclared favorable replay tradeoffs. Never promote based solely on a forced margin, teaching-only pair, or a single fresh case.')
    if mode=='live' and not bell_only:
        parent=json.loads((DATA/'results/fixed/decision.json').read_text())
        decision['provisionally_retain_joint']=bool(decision['behavioral_qualification_this_mode'] and parent['behavioral_qualification_this_mode'])
    save(out/'decision.json',decision)
    print(json.dumps({k:v for k,v in decision.items() if k not in ('decision_scope','teaching_pass_heldout_failure')}))
    return decision
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fixed','live']);p.add_argument('--bell-only',action='store_true');a=p.parse_args()
    score(a.mode,a.bell_only)
