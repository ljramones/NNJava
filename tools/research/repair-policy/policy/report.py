"""Produce a compact decision record after completed phases. Reads only available evaluated splits."""
from core import *
OUT=HOME/'results'
def main():
    z=load(OUT/'frozen-training.json')
    promo=load(OUT/'promotion.json')
    q=load(OUT/'qualification.json')
    report=dict(actions=z['actions'],training_rules=z['rules'],unchanged_target=BASE,
                  generated_pair_primary=True,trained_parent_sha256=z['parent']['weights'],
                  candidate_promoted=promo['promoted'],retained_rule=promo['harness'],
                  development_proposal_variation=dict(target=q['distinct_top_actions'],rule=q['distinct_top_rules'],
                      correctly_reversed_target_preferences=len(q['development_correct_opposing_repair_diagnoses']),
                      correctly_reversed_rule_preferences=len(q['development_correct_opposing_rule_diagnoses'])),
                  rounds=[{k:h[k] for k in ('round','parent_rule','proposal','mean_before','mean_continuation','mean_proposed','promoted')} for h in promo['training_work']],sets={})
    requirements=[]; semantic_support=[]
    for scope in ('fresh','sealed'):
        if not (OUT/f'contest-a-{scope}.json').exists():continue
        a=load(OUT/f'contest-a-{scope}.json'); b=load(OUT/f'contest-b-{scope}.json')
        tab=dict(repair_policies={k:dict(mean_pair_accuracy=v['mean_quality'],gain=v['mean_gain'],trials=v['trials'],logical_pass_tokens=v['work']['pass_tokens'],family_means=v['families']) for k,v in a['arms'].items()},
                 compared_policy=a['numerator'],paired_repair_differences=a['comparisons'],
                 oracle_ceiling=a['ceilings']['oracle_mean'],problems_all_actions_at_floor=a['ceilings']['all_configurations_at_floor'],
                 target_choice_counts={k:dict(collections.Counter(x['first'] for x in rr)) for k,rr in a['case_ledgers'].items()})
        if 'events' in b:
            checks=[b['comparisons'][j] for j in ('parent','continuation','best-static-rule','unchanged-rule')]
            tab.update(common_learner=dict(unit=b['unit'],choices=b['observed_rule_choices_by_proposer'],
              identical_parent_and_successor=b['identical_rule_choices_parent_vs_successor'],
              paired_differences=b['comparisons']))
            requirements.append(all(k['mean']>0 for k in checks))
            semantic_support.append(len(b['observed_rule_choices_by_proposer']['successor'])>1)
        else: tab['common_learner']=b
        report['sets'][scope]=tab
    if not promo['promoted']:
        claim='No successor cleared promotion. The planned common-learner test cannot support a recursive-improvement claim.'
    elif len(requirements)!=2:
        claim='A successor cleared validation. Transfer of rule selection to fresh learners is unconfirmed without both positive independent comparisons.'
    elif all(requirements) and all(semantic_support) and q['evidence_responsive_rule_demonstrated']:
        claim='Direction reproduced against all matched learning-rule controls and rule choices varied by diagnostic. Review paired uncertainty and measured costs before any positive claim.'
    else:
        claim='A successor cleared promotion. The joint evidence does not establish bounded improvement in learning-rule selection.'
    if (OUT/'forced-development-rule-controls.json').exists():
        forced=load(OUT/'forced-development-rule-controls.json')
        report['engineering_controls']=[dict(round=f['round'],proposal=f['proposal'],
            qualities={k:v['mean_validation_quality'] for k,v in f['external_controls'].items()},
            identity={k:{field:x for field,x in v.items() if field in ('delta_l2_vs_equal_stock_update','individual_generated_transitions_from_equal_stock','complete_generated_pair_transitions_from_equal_stock','changed_selected_problems_vs_equal_stock')} for k,v in f['matched_rule_weight_checks'].items()}) for f in forced]
    if (OUT/'wording.json').exists():
        report['wording_control']=load(OUT/'wording.json')
    meta=load(MODEL/'features-cost.json')['features']
    report['frozen_embedding_setup_cost']=dict(strings=len(meta),seconds=sum(v['seconds'] for v in meta.values()),token_passes=sum(v['token_passes'] for v in meta.values()))
    report['decision']=claim
    report['inference_scope']='Frozen LoopFormer 278M plus small trained head, fixed text binding families and available edits. All cold rankers use validated precomputed LoopFormer features. No general recursive self-improvement claim.'
    save(OUT/'verdict.json',report)
    print(claim)
if __name__=='__main__':main()
