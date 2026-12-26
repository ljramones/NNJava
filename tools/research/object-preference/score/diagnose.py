"""Read the forced full-object scores alongside cold behavior, preserving per-ID raw log probabilities."""
from pathlib import Path
import argparse
from collections import defaultdict
import json,math
from analyze import PAIRS,PRIMARY,VIEWS,read,rows,write,lines

def main(root,out,pairs):
    cold=rows(out/'items.jsonl');coldkey={(x['sample'],x['pair'],x['id'],x['arm'],x['order'],x['step']):x for x in cold}
    observations=[];comparison=[]
    for p in pairs:
        directory=root/'runs'/f'{p}-cold'
        for src,sample in [('margins.jsonl','standard'),('budget-margins.jsonl','budget')]:
            f=directory/src
            if not f.exists():continue
            recs=rows(f)
            rec={(z['id'],z['arm'],z['order'],z['step']):z for z in recs}
            for (id,arm,order,step),z in rec.items():
                key=(sample,p,id,arm,order,step)
                c=coldkey[key]
                assert math.isclose(z['margin'],z['full_correct']-z['full_alternative'],abs_tol=1e-8)
                assert math.isclose(z['first_margin'],z['first_correct']-z['first_alternative'],abs_tol=1e-8)
                observations.append({**z,'pair':p,'sample':sample,'free_correct':c['correct'],'template':c['template'],'side':c['side']})
                if arm!='preference':continue
                mate=next(x for x in recs if x['id']==id and x['arm']=='kl' and x['order']==order and (sample=='budget' or x['step']==step))
                comparison.append(dict(pair=p,sample=sample,id=id,order=order,candidate_step=step,baseline_step=mate['step'],template=c['template'],side=c['side'],
                    correct_logp_delta=z['full_correct']-mate['full_correct'],alternative_logp_delta=z['full_alternative']-mate['full_alternative'],
                    full_margin_delta=z['margin']-mate['margin'],first_margin_delta=z['first_margin']-mate['first_margin'],
                    candidate_full_margin=z['margin'],baseline_full_margin=mate['margin'],candidate_first_margin=z['first_margin'],candidate_full_correct_logp=z['full_correct'],
                    candidate_full_alternative_logp=z['full_alternative'],baseline_full_correct_logp=mate['full_correct'],baseline_full_alternative_logp=mate['full_alternative'],
                    improved_margin_by_suppression_only=z['margin']>mate['margin'] and z['full_correct']<=mate['full_correct'],free_correct=c['correct']))
    lines(out/'forced-values.jsonl',observations);lines(out/'forced-vs-kl.jsonl',comparison)
    stages=[]
    for p in pairs:
        for o in ('AB','BA'):
            base=[x for x in comparison if x['sample']=='standard' and x['pair']==p and x['order']==o and x['candidate_step']==96]
            assert len(base)==12
            S=lambda pred,views:[x for x in base if x['template'] in views and pred(x)]
            taught_both=len(S(lambda x:x['candidate_full_margin']>0,['teaching']))==2
            taught_benefit_both=len(S(lambda x:x['full_margin_delta']>0,['teaching']))==2
            held=len(S(lambda x:x['candidate_full_margin']>0,PRIMARY))==8
            free=len(S(lambda x:x['free_correct'],PRIMARY))==8
            stages.append(dict(pair=p,order=o,teaching_both_complete_objects_preferred=taught_both,
                teaching_both_margins_improved_over_KL=taught_benefit_both,all_heldout_forced_preferences_correct=held,all_heldout_answers_correct=free,
                first_failing_stage=('none' if free else 'teaching_forced' if not taught_both else 'heldout_forced' if not held else 'free_generation'),raw_loss_vs_KL=sum(x['improved_margin_by_suppression_only'] for x in base if x['template']=='teaching')))
    write(out/'failure-stage.json',stages)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--bell-only',action='store_true');ap.add_argument('--out',type=Path)
    z=ap.parse_args();main(z.root,z.out or z.root/'score'/('results-bell' if z.bell_only else 'results'),('bell',) if z.bell_only else PAIRS)
