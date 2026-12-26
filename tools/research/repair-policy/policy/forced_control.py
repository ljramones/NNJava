"""Export the preregistered equal-budget engineering controls separately from the policy verdict."""
from core import *
out=HOME/'results'
pv=load(out/'promotion.json')
z=load(out/'frozen-training.json');train=DB('train',z['actions']);bank=Bank(); current=Head.restore(load(out/'parent.weights.json'));val=DB('promotion',z['actions'])
answer=[]
for rnd in pv['training_work']:
    comp=rnd['engineering_controls_excluded_from_promotion']
    ex=train_rows(train,z['revision_problem_groups'][rnd['round']-1],bank)
    verified={}
    for rule in comp:
        trial=current.clone()
        fit_rule(trial,ex,rule,z['fit_epochs']['round'])
        scores=evaluate(val,val.problems,trial,bank,z['trial_budget'])
        assert mean_quality(scores)==comp[rule]['mean_validation_quality']
        verified[rule]=dict(per_problem=[dict(problem=r['problem'],selected=r['selected'],first=r['first'],quality=r['held'][0]) for r in scores],weights_sha256=hashlib.sha256(np.asarray(trial.w,dtype='<f8').tobytes()).hexdigest(),
                           vector=trial.w)
    raw=verified[rnd['parent_rule']]['vector']
    for rule,ctrl in verified.items():
        ctrl['delta_l2_vs_equal_stock_update']=float(np.linalg.norm(ctrl.pop('vector')-raw))
        base=verified[rnd['parent_rule']]['per_problem']
        item=collections.Counter(); pair=collections.Counter()
        for a,b in zip(ctrl['per_problem'],base):
            ids=val.ids(a['problem'],'test')
            old,new=b['selected'],a['selected']
            for i in ids:
                before,after=val.pred[old][i]['correct'],val.pred[new][i]['correct']
                item[str(int(before))+'->'+str(int(after))]+=1
            for tag in {val.items[i]['pair_id'] for i in ids}:
                before,after=[val.stats(val.pairs[tag],v)[0] for v in (old,new)]
                pair[str(int(before))+'->'+str(int(after))]+=1
        ctrl['individual_generated_transitions_from_equal_stock']=item
        ctrl['complete_generated_pair_transitions_from_equal_stock']=pair
        for field in ('selected','first','quality'):
            ctrl['changed_'+field+'_problems_vs_equal_stock']=[a['problem'] for a,b in zip(ctrl['per_problem'],base) if a[field]!=b[field]]
    if rnd['promoted']:current=Head.restore(load(out/f'round{rnd["round"]}-proposed.weights.json'))
    answer.append(dict(diagnostics=valid_rules(ex)[1],matched_rule_weight_checks=verified,round=rnd['round'],proposal=rnd['proposal'],old=rnd['parent_rule'],quality_parent=rnd['mean_before'],
                       cap=rnd['cost']['cap'],external_controls=comp,
                       selection_policy='Only the parent-selected edit was eligible to promote. Other outcomes never changed the incumbent or the frozen fresh target menu.'))
save(out/'forced-development-rule-controls.json',answer)
