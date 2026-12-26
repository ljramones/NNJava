"""Determine how much of the failed forward KL is explained by each engine's mass on native top two IDs."""
from pathlib import Path
import csv,math
from trace_scores import TARGET
from score_panel import table
import sys
root=Path(sys.argv[1]); sys.path.insert(0,str(Path(sys.argv[2])/'step10'))
from score import logits
out=[]
for doc,target in TARGET.items():
    tokens=[int(r['input_token']) for r in csv.DictReader((root/'native-all'/doc/'tokens.csv').open())]
    for pos in [63,target]:
        f=f'logits-{pos}.f32'; ref=logits(root/'native-all'/doc/f)[0]
        native=sorted(range(len(ref)),key=ref.__getitem__,reverse=True)[:2]
        def softmax(x):
            z=max(x);exp=[math.exp(v-z) for v in x];ss=math.fsum(exp);return [e/ss for e in exp]
        P=softmax(ref);a,b=native; top=P[a]+P[b]
        for arm in ['packed','direct']:
            alt=logits(root/'nn-all'/doc/arm/f)[0];Q=softmax(alt);s=Q[a]+Q[b]
            total=math.fsum(i*math.log(i/j) for i,j in zip(P,Q))
            within=math.fsum(P[t]*math.log((P[t]/top)/(Q[t]/s)) for t in native)
            outsideP=math.fsum(v for i,v in enumerate(P) if i not in native);outsideQ=math.fsum(v for i,v in enumerate(Q) if i not in native)
            mass=top*math.log(top/s)+outsideP*math.log(outsideP/outsideQ)
            within_other=math.fsum(P[t]*math.log((P[t]/outsideP)/(Q[t]/outsideQ)) for t in range(len(P)) if t not in native)
            assert abs(total-within-mass-within_other)<1e-12
            expected=tokens[pos+1]
            out.append(dict(document=doc,position=pos,route=arm,first_id=a,second_id=b,native_margin=ref[a]-ref[b],nn_margin=alt[a]-alt[b],
                native_top_two_mass=top,nn_native_top_two_mass=s,total_kl=total,conditional_top_two_kl_weighted=within,coarse_mass_kl=mass,conditional_others_kl_weighted=within_other,
                actual_next_id=expected,native_expected_probability=P[expected],nn_expected_probability=Q[expected]))
table(root/'error-mass.csv',out)
