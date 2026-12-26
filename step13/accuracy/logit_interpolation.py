"""Quantify the oracle correction along the observed logit-error vector that would just attain the frozen KL."""
from pathlib import Path
import math,sys
from score_panel import table
root=Path(sys.argv[1]);sys.path.insert(0,str(Path(sys.argv[2])/'step10'))
from score import logits
rows=[]
for doc,pos in [('legal',388),('technical',102)]:
    name=f'logits-{pos}.f32'; P=logits(root/'native-all'/doc/name)[0]; mx=max(P)
    exp=[math.exp(v-mx) for v in P]; z=math.fsum(exp); exp=[e/z for e in exp]; top=sorted(range(len(P)),key=P.__getitem__,reverse=True)[:2]
    for mode in ['packed','direct']:
        q=logits(root/'nn-all'/doc/mode/name)[0];delta=[b-a for a,b in zip(P,q)];mean=math.fsum(p*x for p,x in zip(exp,delta))
        def kl(f):
            return math.log(math.fsum(p*math.exp(f*d) for p,d in zip(exp,delta)))-f*mean
        lo=0.;hi=1.
        for _ in range(32):
            r=(hi+lo)/2.
            if kl(r)<=.01:lo=r
            else:hi=r
        a,b=top
        rows.append(dict(document=doc,position=pos,route=mode,actual_forward_kl=kl(1),oracle_fraction_corrected_for_kl=1-lo,oracle_fraction_corrected_for_native_pair_order=1-(P[a]-P[b])/(delta[b]-delta[a])))
table(root/'logit-interpolation.csv',rows)
