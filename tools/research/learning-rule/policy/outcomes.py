"""Document-level learning curves, exact paired contrasts, and work-accounted decisions."""
from fractions import Fraction
from collections import Counter
from pathlib import Path
import json
from controller import HERE, RULES, CONTENDERS, by_pair, difference, read, save
from statistics28 import summarize,draws

CHARGES = ("updates","loss_terms","source_forward_positions","student_forward_positions","source_prompt_tokens",
           "student_prompt_tokens","source_prefills","student_prefills","source_advancing_calls",
           "student_advancing_calls","elapsed_seconds","model_process_seconds")
def cumulative(steps):
    total={k:0 for k in CHARGES};total["paid_trials"]=0;out=[]
    for step in steps:
        for cost in step["costs"]:
            assert isinstance(cost["attempts"],list) and len(cost['attempts'])==1
            for k in CHARGES:total[k]+=cost[k]
            total["paid_trials"]+=int(cost["updates"]>0)
        out.append(total.copy())
    return out
def summary(a):
    pi=a["pairs"];dual=[p for p in pi if p["later_correct"] is not None]
    return dict(complete=sum(p["complete"] for p in pi),pairs=len(pi),
        early_in_two_field_pairs=sum(p["first_correct"] for p in dual),late_in_two_field_pairs=sum(p["later_correct"] for p in dual),two_field_pairs=len(dual),
        neighboring_correct=sum(p["neighbor_correct"] for p in pi),unrelated_correct=sum(q["correct"] for q in a["retention"]),
        natural_stops=a["natural_end"])
def contrast(a,b):
    row=difference(a,b);aa,bb=by_pair(a),by_pair(b)
    docs=sorted({k[0] for k in aa});family={d:next(v["family"] for k,v in aa.items() if k[0]==d) for d in docs}
    for field in ("complete","later_correct","first_correct","neighbor_correct"):
        delta={}
        for d in docs:
            ids=[k for k in aa if k[0]==d and aa[k][field] is not None]
            delta[d]=Fraction(sum(int(aa[k][field])-int(bb[k][field]) for k in ids),len(ids))
        row[field+"_uncertainty"]=summarize(docs,delta,family)
    return row
def first_attainment(stages):
    blocks=[by_pair(g) for g in stages];docs=sorted({k[0] for k in blocks[0]})
    vals=[[sum(int(a[k]['complete'])-int(blocks[0][k]['complete']) for k in blocks[0] if k[0]==d)
           for d in docs] for a in blocks]
    def crossing(inds):
        for t,n in enumerate(vals):
            if sum(n[i] for i in inds)>=len(inds)/4: return t
        return None
    result=crossing(range(len(docs)))
    boot=Counter(crossing(sample) for sample in draws(len(docs)))
    return dict(first_observed_stage=result,right_censored=result is None,additional_pairs_required=len(docs)/4,
          document_bootstrap_frequency={"unreached" if k is None else str(k):v/10000 for k,v in boot.items()})
def training_budget(c):
    return tuple(c[k] for k in ('updates','loss_terms'))
def attained(c):
    return (c["elapsed_seconds"],c["source_forward_positions"],c["student_forward_positions"],
            c["source_prompt_tokens"],c["student_prompt_tokens"])
def within(c,other):
    return all(x<=y for x,y in zip(attained(c),attained(other)))
def protected(delta):
    return delta["neighbor"]>=-1 and not delta["retention_lost"]
def board(rows, work):
    controls=["fixed-learner","fixed-search"];all_arms=controls+["successor"]
    curves={};reach={k:first_attainment(rows[k]) for k in all_arms}
    for who in all_arms:
        curves[who]=[]
        base=rows[who][0];prev=base
        for i,g in enumerate(rows[who]):
            gains=difference(g,base)
            curves[who].append(dict(stage=i,quality=summary(g),cost=work[who][i],
                versus_initial=gains,gains_losses_since_prior_checkpoint=difference(g,prev),
                gained_pairs_per_attempt=(len(gains["gained"])/i if i else None),
                net_pairs_per_attempt=(gains["complete"]/i if i else None)))
            prev=g
    by_stage={};envelopes={};efficiency={}
    for ctrl in controls:
        pair={}
        for t in (0,1,2):
            pair[str(t)]=contrast(rows['successor'][t],rows[ctrl][t])
            assert training_budget(work['successor'][t])==training_budget(work[ctrl][t]),"unmatched paid exposures/losses"
        by_stage[ctrl]=pair
        # Latest available complete checkpoint of each under a joint resource envelope.
        # Evaluate the candidate at the latest stage using no more work than the control's final stage.
        feasible=[j for j in range(3) if within(work['successor'][j],work[ctrl][2])]
        k=max(feasible,default=None)
        if k is None:
            envelopes[ctrl]={"non_extrapolated_candidate_stage":None}
        else:
            envelopes[ctrl]=dict(non_extrapolated_candidate_stage=k,control_stage=2,
                candidate_cost=work["successor"][k],control_cost=work[ctrl][2],contrast=contrast(rows["successor"][k],rows[ctrl][2]))
        s=reach['successor']['first_observed_stage'];c=reach[ctrl]['first_observed_stage']
        earlier=s is not None and c is not None and s<c
        e=dict(candidate_stage=s,control_stage=c,eligible_crossing=earlier)
        if earlier:
            dd=contrast(rows["successor"][s],rows[ctrl][c]);sc,cc=work['successor'][s],work[ctrl][c]
            e.update(contrast=dd,lower_cost=(within(sc,cc) and sc["loss_terms"]<cc["loss_terms"] and sc["elapsed_seconds"]<cc["elapsed_seconds"] and
                sc["source_forward_positions"]+sc["student_forward_positions"]<cc["source_forward_positions"]+cc["student_forward_positions"]),
                noninferior=dd["complete_uncertainty"]["paired_95_ci"][0]>=-1/32 and protected(dd))
        efficiency[ctrl]=e
    def valuable(d):
        return d["complete"]>=2 and d["complete_uncertainty"]["paired_95_ci"][0]>0 and protected(d)
    quality=all(valuable(by_stage[c]["2"]) and envelopes[c]["non_extrapolated_candidate_stage"] is not None and valuable(envelopes[c]["contrast"]) for c in controls)
    fast=all(d.get('lower_cost') and d.get('noninferior') for d in efficiency.values())
    def clean_start(stage):return not difference(rows["successor"][stage],rows["successor"][0])["retention_lost"]
    return dict(curves=curves,attainment=reach,matched_training_comparisons=by_stage,common_attained_cost=envelopes,earlier_efficiency=efficiency,
                decision=dict(same_budget_quality=quality and clean_start(2),earlier_comparable=fast and clean_start(reach["successor"]['first_observed_stage']),
                    advance_independent_confirmation=bool(quality and clean_start(2) or fast and clean_start(reach["successor"]['first_observed_stage']))))
def main():
    selected=read(HERE/'contest-checkpoints.json')['contenders']
    test=read(HERE/'test-prediction-freeze.json')
    idx={(x['who'],x['stage']):x for x in test['phases']}
    rows={who:[read(HERE/'observed'/(idx[who,i]['name']+'-score.json')) for i in range(3)] for who in CONTENDERS}
    work={who:cumulative(selected[who]) for who in CONTENDERS}
    start=rows[CONTENDERS[0]][0]
    for who in CONTENDERS:assert by_pair(start)==by_pair(rows[who][0]),"Different untouched model outcomes"
    result=board(rows,work)
    result.update(development_search_costs=read(HERE/'selection.json')['development_costs'],read_only_fresh_test_costs=test['read_only_costs'])
    save(HERE/'fresh-results.json',result)
    print(json.dumps(result['decision']))
if __name__=='__main__':
    main()
