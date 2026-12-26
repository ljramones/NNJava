"""CPU-only pre-registration, fit, restart and cold-start contests."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from core import *

OUT=HOME/'results'
E_BASE=36
E_FOLD=16
E_BOOT=45
E_EDIT=24

def outwrite(name,obj):
    save(OUT/name,obj)
def log(event,**fields):
    addlog(OUT/'chronological-policy.jsonl',dict(event=event,time_unix=time.time(),**fields))
def state(name,head,rule):
    wp=OUT/(name+'.weights.json')
    rp=OUT/(name+'.rule.json')
    save(wp,head.checkpoint())
    save(rp,{'rule':rule,'assign_action_omission_credit':bool(rule_flags(rule)&1),
             'balance_failure_categories':bool(rule_flags(rule)&2)})
    return dict(weights=sha(wp),harness=sha(rp),optimizer_step=head.n)
def readhead(name):
    return Head.restore(load(OUT/(name+'.weights.json')))
def chkrule(name):
    return load(OUT/(name+'.rule.json'))['rule']
def request():
    return load(HOME.parent/'model'/'selection.json')['actions']
def prereqs(split):
    assert (MODEL/(split+'-complete.json')).is_file(),split
def init():
    OUT.mkdir(exist_ok=True)
    return Bank()
def safe_fit(h,ex,r,n,cap=None):
    costs=fit_rule(h,ex,r,n)
    if cap is not None:
        assert costs['training_example_pass_tokens']+costs['omission_replay_pass_tokens']<=cap
    return costs
def rule_diagnosis(db,p,learner,bank):
    start=db.diagnosis(p)
    action,scores=learner.ranked(bank,start,db.actions,'repair')
    a=action[0]
    ids=db.ids(p,'support')
    return db.diagnosis(p,a),dict(problem=p,chosen=a,ranking=action,score=scores,
        before=db.stats(ids,BASE),after=db.stats(ids,a),work=db.cost(ids,a))

def qualify(db,head,bank,rules,rule_gain):
    cases=[]
    for p in db.problems:
        e=db.diagnosis(p)
        ranked,s=head.ranked(bank,e,db.actions,'repair')
        assert head.ranked(bank,e,list(reversed(db.actions)),'repair')[0]==ranked
        q={a:db.stats(db.ids(p,'test'),a)[0] for a in db.actions}
        optimal=[a for a in db.actions if q[a]==max(q.values())]
        # Buttons A/B/C are mapped to rotated descriptions before scoring, and removed before encoding.
        for shift in range(len(db.actions)):
            orders=db.actions[shift:]+db.actions[:shift]
            anonymized={chr(65+i):a for i,a in enumerate(orders)}
            exposed=[anonymized[k] for k in sorted(anonymized)]
            assert head.ranked(bank,e,exposed,'repair')[0]==ranked
        re,_=rule_diagnosis(db,p,head,bank)
        opts,rs=head.ranked(bank,re,rules,'rule')
        obs=rule_gain[p]
        maxr=max(obs.values()); successful=[k for k,v in obs.items() if v==maxr]
        cases.append(dict(problem=p,ranked=ranked,model_scores=s,generated_quality=q,optimal=optimal,
                          rule_rank=opts,rule_scores=rs,pilot_rule_quality=obs,optimal_rule=successful))
    diff_best=[(a['problem'],b['problem']) for i,a in enumerate(cases) for b in cases[i+1:]
               if len(a['optimal'])==len(b['optimal'])==1 and a['optimal']!=b['optimal']]
    opposing_correct=[(a['problem'],b['problem']) for i,a in enumerate(cases) for b in cases[i+1:]
               if len(a['optimal'])==len(b['optimal'])==1 and a['optimal']!=b['optimal']
               and a['ranked'][0] in a['optimal'] and b['ranked'][0] in b['optimal']]
    rule_opposing_correct=[(a['problem'],b['problem']) for i,a in enumerate(cases) for b in cases[i+1:]
               if len(a['optimal_rule'])==len(b['optimal_rule'])==1 and a['optimal_rule']!=b['optimal_rule']
               and a['rule_rank'][0] in a['optimal_rule'] and b['rule_rank'][0] in b['optimal_rule']]
    return dict(cases=cases,distinct_top_actions=sorted({q['ranked'][0] for q in cases}),
     distinct_top_rules=sorted({q['rule_rank'][0] for q in cases}),
     development_correct_opposing_repair_diagnoses=opposing_correct,
     development_available_opposing_repair_diagnoses=diff_best,
     development_correct_opposing_rule_diagnoses=rule_opposing_correct,
     rotated_permutations_checked=sum(len(db.actions) for _ in cases),
     evidence_responsive_repair_demonstrated=bool(opposing_correct),evidence_responsive_rule_demonstrated=bool(rule_opposing_correct))

def train():
    begin=time.perf_counter()
    bank=init(); prereqs('train')
    acts=request(); d=DB('train',acts); bud=cap_from(d)
    all_ex=train_rows(d,d.problems,bank)
    rules,signals=valid_rules(all_ex)
    fixed=static_order(d,d.problems)
    obj=Head(len(all_ex[0].x))
    costs=[]
    folds=splitfolds(d)
    pilot={}; pilot_diagnoses={}; outer=[]
    for j,fold in enumerate(folds):
        train_ps=[p for p in d.problems if p not in fold]
        ex=[ex for ex in all_ex if ex.problem in train_ps]
        cold=Head(len(ex[0].x))
        costs.append(dict(fold=j,arm='pilot-core',**safe_fit(cold,ex,'r0',E_BASE)))
        for p in fold:
            pilot[p]={}; pilot_diagnoses[p]=rule_diagnosis(d,p,cold,bank)
        for rule in rules:
            h=cold.clone()
            costs.append(dict(fold=j,arm='pilot-comparator',**safe_fit(h,ex,rule,E_FOLD)))
            for p in fold:
                rr=eval_one(d,p,h,bank,bud)
                pilot[p][rule]=rr['held'][0]
                outer.append(dict(fold=j,rule=rule,problem=p,selected=rr['selected'],observed_first=rr['first'],quality=rr['held'][0],work=rr['work']))
    costs.append(dict(arm='parent-warmup',**safe_fit(obj,all_ex,'r0',E_BASE)))
    x=[u.x for u in all_ex]; y=[u.final for u in all_ex]; w=[.5/len(all_ex)]*len(x)
    for p in d.problems:
        # Evidence available before choosing the rule. Bootstrap outcomes come from external fold evaluation.
        e=pilot_diagnoses[p][0]
        for rule,v in pilot[p].items():
            x.append(bank.feature(e,rule,'rule')); y.append(v-np.mean(list(pilot[p].values())))
            w.append(.5/(len(d.problems)*len(rules)))
    t=obj.fit(x,y,w,E_BOOT)
    costs.append(dict(arm='joint-bootstrap',examples=len(x),updates=E_BOOT,seconds=t,
                      feature_source='already measured development traces and cross-fold rule outcomes'))
    h=state('parent',obj,'r0')
    best_rule=sorted(available_edits('r0',rules),key=lambda a:(-np.mean([v[a] for v in pilot.values()]),a))[0]
    qual=qualify(d,obj,bank,rules,pilot)
    outwrite('qualification.json',qual)
    compare_parent=state('parent-reload',obj.clone(),'r0')
    assert compare_parent==h
    group1=set(folds[0]+folds[2]); group2=set(d.problems)-group1
    groups=[sorted(group1),sorted(group2)]
    if not group1 or not group2: raise ValueError('insufficient stratified training folds')
    caps=[]
    for grp in groups:
        ex=[e for e in all_ex if e.problem in grp]
        caps.append(sum(x.work+x.replay for x in ex))
    frozen=dict(qualification=signals,actions=acts,rules=rules,static_order=fixed,static_rule=best_rule,
        trial_budget=bud,fit_budget_pass_tokens_by_round=caps,revision_problem_groups=groups,
        fit_epochs=dict(original=E_BASE,fold=E_FOLD,joint=E_BOOT,round=E_EDIT),
        parent=h,phase_stats=str(HOME/'protocol.json'),protocol_hash=sha(HOME/'protocol.json'),
        training_source_hashes={f.name:sha(f) for f in sorted((MODEL/'train').glob('*.jsonl'))},
        policy_sources={f.name:sha(f) for f in (HOME/'core.py',HOME/'run.py',HOME/'ranker.py',HOME/'embedding-input.json')},
        embeddings_hash=sha(MODEL/'features.json'),primary_fixture_hash=sha(DATA/'train.jsonl'),
        parent_feature_repeat_record=qual['cases'][0],development_elapsed_seconds=time.perf_counter()-begin,training_work_convention='Virtual logical cost conservatively counts every observation used per transcript even when shared across examples, including support baseline/original diagnostics, hypothetical previous trial, and omitted-action replay. Common target-model GPU work was physically performed once in the matching model phase, then reused by both arms. Epochs reuse that frozen training pool. CPU ranking and optimizer time reported separately.',
        feature_cost_note='Complete frozen BF16 diagnostic phrase bank charged once in model results feature metadata; score construction and head evaluation included in paired CPU timings.')
    outwrite('frozen-training.json',frozen);outwrite('pilot-comparisons.json',dict(outer=outer,source_diagnoses={p:v[1] for p,v in pilot_diagnoses.items()}));outwrite('training-cost.json',costs)
    log('parent frozen before reading promotion, fresh or sealed scores',parent=h,edits=rules,static_rule=best_rule)
    print(json.dumps({k:frozen[k] for k in ('actions','rules','parent','static_rule','trial_budget','development_elapsed_seconds')}),flush=True)

def reload_check(name):
    bank=Bank(); a=readhead(name); z=load(OUT/'frozen-training.json')
    d=DB('train',z['actions'])
    x=d.diagnosis(d.problems[0]); labels=z['actions']+z['rules']
    scores={k:a.score(bank,x,k,'rule' if k.startswith('r') and len(k)==2 else 'repair') for k in labels}
    bits={k:float(v).hex() for k,v in scores.items()}
    rule=chkrule(name)
    exercise=a.clone(); examples=train_rows(d,d.problems,bank)
    safe_fit(exercise,examples,rule,1)
    print(json.dumps(dict(name=name,scores=bits,state=sha(OUT/(name+'.weights.json')),rule=rule,
        harness_sha256=sha(OUT/(name+'.rule.json')),one_update_under_reloaded_harness_sha256=hashlib.sha256(np.asarray(exercise.w,dtype='<f8').tobytes()).hexdigest()),sort_keys=True))

def subprocess_check(names):
    rows=[]
    for name in names:
        cmd=[sys.executable,'-B',str(HOME/'run.py'),'reload','--name',name]
        first=json.loads(subprocess.check_output(cmd,text=True)); second=json.loads(subprocess.check_output(cmd,text=True))
        assert first==second
        rows.append(first)
    assert rows[0]['scores']==rows[1]['scores']
    return rows

def promotion():
    bank=init(); prereqs('promotion')
    z=load(OUT/'frozen-training.json')
    d=DB('train',z['actions']); v=DB('promotion',z['actions'])
    bud=z['trial_budget']; rules=z['rules']; acts=z['actions']
    cur=readhead('parent'); cum=cur.clone();cr='r0'; initw=cur.clone()
    hist=[]; promotions=[]; changes=[]; calltimes=[]
    for j,ps in enumerate(z['revision_problem_groups']):
        cap=z['fit_budget_pass_tokens_by_round'][j]
        ex=train_rows(d,ps,bank)
        own_diagnoses=[rule_diagnosis(d,p,cur,bank) for p in ps]
        pool_e=np.mean([x[0] for x in own_diagnoses],axis=0)
        avail=available_edits(cr,rules)
        ranked,rs=cur.ranked(bank,pool_e,avail,'rule')
        proposal=ranked[0]
        log('rule proposed',round=j+1,proposer_rule=cr,available=avail,choice=proposal,ranking=ranked,scores=rs,
            diagnostic={k:float(v) for k,v in zip(DIAGNOSTICS,pool_e)},actual_parent_support_trials=[x[1] for x in own_diagnoses],budget=cap)
        fixed=cum.clone();cost_c=safe_fit(fixed,ex,'r0',E_EDIT,cap);cum=fixed
        cc=state(f'round{j+1}-cumulative',cum,'r0')
        before=evaluate(v,v.problems,cur,bank,bud)
        # This stock continuation shares the exact weights, optimizer, examples, and step count with revision.
        cont=cur.clone();cost_o=safe_fit(cont,ex,cr,E_EDIT,cap)
        after_o=evaluate(v,v.problems,cont,bank,bud)
        revision=cur.clone();cost_r=safe_fit(revision,ex,proposal,E_EDIT,cap)
        after=evaluate(v,v.problems,revision,bank,bud)
        promoted=proposal!=cr and mean_quality(after)>max(mean_quality(before),mean_quality(after_o))
        # These are fixed engineering comparisons and cannot trigger promotion.
        benchmarks={}
        for other in avail:
            if other==proposal:
                quality=mean_quality(after); measurement=cost_r
            elif other==cr:
                quality=mean_quality(after_o); measurement=cost_o
            else:
                outsider=cur.clone(); measurement=safe_fit(outsider,ex,other,E_EDIT,cap)
                quality=mean_quality(evaluate(v,v.problems,outsider,bank,bud))
            benchmarks[other]=dict(mean_validation_quality=quality,cost=measurement,selected_by_parent=(other==proposal))
        sr=state(f'round{j+1}-proposed',revision,proposal)
        sc=state(f'round{j+1}-matched',cont,cr)
        hist.append(dict(round=j+1,parent_rule=cr,proposal=proposal,available=avail,scores=rs,
            mean_before=mean_quality(before),mean_continuation=mean_quality(after_o),mean_proposed=mean_quality(after),
            proposed=sr,matched=sc,cumulative_original=cc,promoted=promoted,
            proposed_minus_parent=diff(after,before),proposed_minus_matched=diff(after,after_o),
            cost=dict(cumulative=cost_c,matched=cost_o,proposed=cost_r,cap=cap),engineering_controls_excluded_from_promotion=benchmarks,
            validation_cases=dict(parent=before,continuation=after_o,proposed=after)))
        if promoted:
            changed=np.nonzero(cur.w!=revision.w)[0]
            changes.append(dict(round=j+1,old=cr,new=proposal,delta_w={str(k):float(revision.w[k]-cur.w[k]) for k in changed},
                                      before_optimizer_step=cur.n,after_optimizer_step=revision.n))
            cur=revision;cr=proposal;promotions.append(proposal)
        log('validation gate',round=j+1,promoted=promoted,proposal=proposal,before=mean_quality(before),
            matched=mean_quality(after_o),revised=mean_quality(after),rule_now=cr)
        if proposal==hist[-1]['parent_rule']:
            break
    ch=state('continuation',cum,'r0')
    states={'parent':z['parent'],'continuation':ch}
    if promotions: states['successor']=state('successor',cur,cr)
    if len(set(promotions))>1:
        static=initw.clone()
        for j,ps in enumerate(z['revision_problem_groups']):
            safe_fit(static,train_rows(d,ps,bank),cr,E_EDIT,z['fit_budget_pass_tokens_by_round'][j])
        states['final-rule-from-start']=state('final-rule-from-start',static,cr)
    capture=subprocess_check(['parent','parent-reload','continuation']+(['successor'] if promotions else []))
    outwrite('cold-reload.json',capture)
    outwrite('exact-diff.json',changes)
    verdict=dict(promoted=bool(promotions),promotions=promotions,harness=cr,branches=states,
                 verdict='qualified successor' if promotions else 'no candidate passed strict independent promotion',
                 training_work=hist,rule_and_policy_stored_separately=True)
    outwrite('promotion.json',verdict)
    print(json.dumps(dict(promotions=promotions,rounds=[(h['parent_rule'],h['proposal'],h['mean_before'],h['mean_continuation'],h['mean_proposed']) for h in hist])),flush=True)
class ColdProposer(Head):
    """A fresh subprocess receives only the permitted diagnosis and option descriptions."""
    def __init__(self,name):
        self.worker=subprocess.Popen([sys.executable,'-B',str(HOME/'ranker.py'),name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.ready=json.loads(self.worker.stdout.readline())
        assert self.ready['weights_sha256']==sha(OUT/(name+'.weights.json')) and self.ready['harness_sha256']==sha(OUT/(name+'.rule.json'))
        self.requests=0
    def ranked(self,unused,e,menu,kind):
        msg=dict(evidence=list(map(float,e)),menu=list(menu),kind=kind)
        self.worker.stdin.write(json.dumps(msg)+'\n'); self.worker.stdin.flush()
        answer=json.loads(self.worker.stdout.readline())
        self.requests+=1
        return answer['rank'],answer['scores']
    def close(self):
        self.worker.stdin.close()
        if self.worker.wait(timeout=15)!=0: raise ValueError('ranker worker failed')
        self.worker.stdout.close()

def evaluate_cold(db,ps,name,bank,budget):
    output=[]
    for p in ps:
        born=time.perf_counter()
        h=ColdProposer(name)
        init_elapsed=time.perf_counter()-born
        try:
            rr=eval_one(db,p,h,bank,budget)
            rr['proposer_process']=dict(init_seconds=init_elapsed,pid=h.ready['pid'],requests=h.requests,
                 weights_sha256=h.ready['weights_sha256'],harness_sha256=h.ready['harness_sha256'],fresh_per_problem=True)
            output.append(rr)
        finally: h.close()
    return output

def ceiling_diagnostics(db,actions=None):
    actions=actions or db.actions
    data=[]
    for p in db.problems:
        ids=db.ids(p,'test')
        alternatives={a:db.stats(ids,a)[:2] for a in actions}
        best=max(k[0] for k in alternatives.values())
        data.append(dict(problem=p,untouched=alternatives.get(BASE),maximum_hindsight_pair_quality=best,
                         actions_at_max=[a for a in alternatives if alternatives[a][0]==best],qualities=alternatives))
    return dict(cases=data,oracle_mean=float(np.mean([r['maximum_hindsight_pair_quality'] for r in data])),
                all_configurations_same_pair_count=sum(len(r['actions_at_max'])==len(actions) for r in data),
                all_configurations_at_floor=sum(r['maximum_hindsight_pair_quality']==0 for r in data))

def contest_b(d,train,bank,z,prom,policies):
    bud=z['trial_budget']; base_rules=available_edits('r0',z['rules'])
    groups={}
    for p in d.problems: groups.setdefault(d.family[p],[]).append(p)
    fam=sorted(groups)
    # Latin-square assignment: each independent learner gets two fresh diagnoses
    # with four source pairs and two entirely different target problems.
    assert len(fam)==4 and all(len(g)==4 for g in groups.values())
    tasks=[]
    for k in range(4):
        current=[sorted(groups[f])[(k+j)%4] for j,f in enumerate(fam)]
        tasks.append(([current[k],current[(k+1)%4]],[current[(k+2)%4],current[(k+3)%4]]))
    used=[p for src,tgt in tasks for p in src+tgt]
    assert len(set(used))==len(used) and sorted(used)==sorted(d.problems)
    arms={k:[] for k in (*policies,'unchanged-rule','best-static-rule','untrained-learner')}
    events=[]
    def merged(k, target_cases):
        mean_of=lambda field:np.mean([t[field] for t in target_cases],axis=0).tolist()
        return dict(problem=f'{d.split}-learner-{k}',family='+'.join(t['family'] for t in target_cases),
            gain=float(np.mean([t['gain'] for t in target_cases])),held=mean_of('held'),base=mean_of('base'),
            first_held=mean_of('first_held'),trials=[u for t in target_cases for u in t['trials']],
            work=sum((Counter(t['work']) for t in target_cases),Counter()),external_audit_work=sum((Counter(t['external_audit_work']) for t in target_cases),Counter()),target_cases=target_cases)
    for k,(srcs,tgts) in enumerate(tasks):
        rng=np.random.default_rng(SEED+100+k+(1000 if d.split=='sealed' else 0))
        chosen=sorted(rng.choice(train.problems,size=8,replace=False).tolist())
        tr=train_rows(train,chosen,bank)
        new=Head(len(tr[0].x))
        base_cost=safe_fit(new,tr,'r0',E_BASE)
        ex=train_rows(d,srcs,bank,part='support',e_part='support')
        max_cap=2*z['fit_budget_pass_tokens_by_round'][0]
        own=[rule_diagnosis(d,p,new,bank) for p in srcs]
        e=np.mean([x[0] for x in own],axis=0)
        available_on_instance,signal=valid_rules(ex)
        b=merged(k,[eval_one(d,t,new,bank,bud) for t in tgts])
        arms['untrained-learner'].append(b)
        choices={}
        for name,h in policies.items():
            remote=ColdProposer(name)
            try:
                rank,sc=remote.ranked(bank,e,base_rules,'rule')
                choices[name]=dict(rule=rank[0],ranking=rank,scores=sc,pid=remote.ready['pid'],weights_sha256=remote.ready['weights_sha256'])
            finally: remote.close()
        choices['unchanged-rule']=dict(rule='r0')
        choices['best-static-rule']=dict(rule=z['static_rule'])
        assert z['static_rule'] in base_rules
        outputs={}; scores={}
        states={}; costs={}
        # Independently materialize all *eligible* menus on the identical learner,
        # even if no proposer picked one. Only the actual proposals enter the contest.
        rule_states={}
        for rule in base_rules:
            clone=new.clone();co=safe_fit(clone,ex,rule,E_EDIT,max_cap)
            rule_states[rule]=(clone,co,hashlib.sha256(np.asarray(clone.w,dtype='<f8').tobytes()).hexdigest())
        for name,record in choices.items():
            rule=record['rule']; clone,training,digest=rule_states[rule]
            rr=merged(k,[eval_one(d,t,clone,bank,bud) for t in tgts])
            signature=(rr['held'],[t['selected'] for t in rr['target_cases']],digest)
            if rule in outputs: assert outputs[rule]==signature
            outputs[rule]=signature
            arms[name].append(rr);scores[name]=rr['held'];states[name]=digest;costs[name]=training
        events.append(dict(diagnosis_problems=srcs,test_problems=tgts,source_pairs=4,diagnostic=e.tolist(),source_learner_trace=[x[1] for x in own],
             choices=choices,selected_qualities=scores,learner_weights_sha256=states,development_warmup=base_cost,training_costs=costs,
             source_and_target_disjoint=True,pre_update_quality=b['held'],initial_learner_sha256=hashlib.sha256(np.asarray(new.w,dtype='<f8').tobytes()).hexdigest(),
             realized_signal=signal,rule_changes_labels_or_weights={r:r in available_on_instance and r!='r0' for r in base_rules},
             realized_rule_update_differs_from_stock={r:i[2]!=rule_states['r0'][2] for r,i in rule_states.items()},
             all_rule_engineering_control_cost={r:i[1] for r,i in rule_states.items()}))
    by_family={}
    for key,members in arms.items():
        fmeans=collections.defaultdict(list)
        for instance in members:
            for rr in instance['target_cases']: fmeans[rr['family']].append(rr['gain'])
        by_family[key]={k:float(np.mean(v)) for k,v in fmeans.items()}
    summary_b=dict(arms={k:summary(v) for k,v in arms.items()},unit='four disjoint learner instances; each uses two fresh source problems and two disjoint target problems',target_families=by_family,
        comparisons={k:diff(arms['successor'],v) for k,v in arms.items() if k!='successor'},
        events=events,observed_rule_choices_by_proposer={h:dict(Counter(e['choices'][h]['rule'] for e in events)) for h in policies},identical_rule_choices_parent_vs_successor=sum(e['choices']['parent']['rule']==e['choices']['successor']['rule'] for e in events))
    return summary_b,arms

def contest(split):
    assert split in ('fresh','sealed')
    bank=init(); prereqs(split)
    z=load(OUT/'frozen-training.json'); pv=load(OUT/'promotion.json')
    d=DB(split,z['actions']); t=DB('train',z['actions'])
    bud=z['trial_budget']
    pnames=['parent','continuation']+(['successor'] if pv['promoted'] else [])+(['final-rule-from-start'] if 'final-rule-from-start' in pv['branches'] else [])
    policies={name:readhead(name) for name in pnames}
    arms={}
    fixed=z['static_order']
    exhaustive_trial_order=[a for a in fixed if a!=BASE]+[BASE]
    for name,p in list(policies.items())+[('fixed-search',fixed),('fixed-use-full-allowance',exhaustive_trial_order),('unchanged',[BASE])]:
        begin=time.perf_counter()
        arms[name]=evaluate_cold(d,d.problems,name,bank,bud) if name in policies else evaluate(d,d.problems,p,bank,bud,menu=([BASE] if name=='unchanged' else None))
        log('contest A completed cold',split=split,arm=name,proposer_state=sha(OUT/(name+'.weights.json')) if name in policies else name,
            seconds=time.perf_counter()-begin,cases=len(arms[name]))
    # Observed opportunity by isolated action axis. This diagnostic never feeds the proposer.
    controls={}
    for name,menu in [('depth-only',[a for a in z['actions'] if a.startswith('q4_')]),
                      ('precision-only',[a for a in z['actions'] if a.endswith('_d4')])]:
        ref=[x for x in z['static_order'] if x in menu]
        controls[name]=evaluate(d,d.problems,ref,bank,bud,menu)
    priority='successor' if pv['promoted'] else 'continuation'
    pre=dict(arms={k:summary(v) for k,v in arms.items()},
             comparisons={k:diff(arms[priority],v) for k,v in arms.items() if k!=priority},
             numerator=priority,eligible_successor=pv['promoted'],
             separated_control_results={k:summary(v) for k,v in controls.items()},
             ceilings=ceiling_diagnostics(d),case_ledgers=arms,axes=controls)
    outwrite(f'contest-a-{split}.json',pre)
    if pv['promoted']:
        b,b_arms=contest_b(d,t,bank,z,pv,policies)
        outwrite(f'contest-b-{split}.json',b)
        outwrite(f'contest-b-{split}-cases.json',b_arms)
    else:
        outwrite(f'contest-b-{split}.json',dict(status='ineligible',reason='no persistent successor passed the separate promotion gate'))
    print(json.dumps(dict(split=split,arms={k:v['mean_quality'] for k,v in pre['arms'].items()},eligible_successor=pv['promoted'],hindsight=pre['ceilings']['oracle_mean'])),flush=True)

def wording():
    src=rows(DATA/'wording.jsonl')
    vals={}
    for a in request()+[ORIG]:
        preds=rows(MODEL/'wording'/(a+'.jsonl'))
        pd={r['id']:r for r in preds}
        measured=sorted({r['split'] for r in src if r['id'] in pd})
        for split in measured:
            primary={r['id']:r for r in rows(MODEL/split/(a+'.jsonl'))}
            groups={}
            for elm in src:
                if elm['split']!=split: continue
                wid=elm['id']
                # Match by source pair and side inferred from the primary fixture, disjoint from proposal.
                pair=elm['pair_id']; side=elm['side']
                groups.setdefault(pair,[]).append((elm['problem'],side,wid))
            pmap={(r['pair_id'],r['side']):r['id'] for r in rows(DATA/(split+'.jsonl'))}
            ct=Counter()
            for pair,items in groups.items():
                old=[bool(primary[pmap[(pair,side)]]['correct']) for _,side,_ in items]
                alt=[bool(pd[wid]['correct']) for _,side,wid in items]
                assert len(old)==len(alt)==2
                ct.update(dict(pairs=1,primary=int(all(old)),wording=int(all(alt)),gained=int(all(alt) and not all(old)),lost=int(all(old) and not all(alt))))
            vals[split+'/'+a]=dict(ct)
    outwrite('wording.json',dict(measured_splits=measured,paired_counts_by_condition=vals,withheld_splits=sorted(set(('train','promotion','fresh','sealed'))-set(measured))))

def main():
    ps=argparse.ArgumentParser(); ps.add_argument('phase',choices=['train','promotion','fresh','sealed','reload','wording']);ps.add_argument('--name')
    args=ps.parse_args()
    if args.phase=='train':train()
    elif args.phase=='promotion':promotion()
    elif args.phase=='reload':reload_check(args.name)
    elif args.phase=='wording':wording()
    else:contest(args.phase)
if __name__=='__main__':main()
