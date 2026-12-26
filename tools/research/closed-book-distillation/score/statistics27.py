"""Paired document contrasts with exact sign-flips and fixed-seed document bootstrap."""
import math
import random
from fractions import Fraction
from functools import lru_cache
from collections import Counter

def mean(v):return sum(v)/len(v)

def percentile(values,p):
    v=sorted(values);i=p*(len(v)-1);k=int(i)
    return v[k]+(v[min(k+1,len(v)-1)]-v[k])*(i-k)

@lru_cache(maxsize=1)
def draws(n):
    rng=random.Random(270027)
    return tuple(bytes(rng.randrange(n) for _ in range(n)) for _ in range(10000))

def summarize(keys, delta, family):
    v=[Fraction(delta[d]) for d in keys]
    unit=math.lcm(*(x.denominator for x in v))
    numbers=[int(x*unit) for x in v]
    sums=Counter({0:1})
    for j in numbers:
        if j:
            tab=Counter()
            for k,n in sums.items():
                tab[k+j]+=n;tab[k-j]+=n
            sums=tab
    observed=abs(sum(numbers))
    p=sum(n for k,n in sums.items() if abs(k)>=observed)/sum(sums.values())
    scale=len(v)*unit
    if len(set(numbers))==1:
        ci=[numbers[0]/unit]*2
    else:
        reps=[sum(numbers[i] for i in sample)/scale for sample in draws(len(v))]
        ci=[percentile(reps,.025),percentile(reps,.975)]
    families=sorted({family[k] for k in keys})
    fmean={f:float(mean([delta[k] for k in keys if family[k]==f])) for f in families}
    loo=[float(mean([delta[k] for k in keys if family[k]!=f])) for f in families if any(family[k]!=f for k in keys)]
    return dict(document_mean_delta=float(mean(v)),paired_95_ci=ci,exact_two_sided_p=p,
                documents_won=sum(x>0 for x in v),documents_lost=sum(x<0 for x in v),documents_tied=v.count(0),
                family_mean_deltas=fmean,leave_one_family_out_range=[min(loo),max(loo)] if loo else [],
                document_deltas={k:float(x) for k,x in zip(keys,v)})

def holm(ps):
    ordered=sorted(ps,key=ps.get);adjusted={};current=0
    for i,k in enumerate(ordered):
        current=max(current,min(1.,(len(ps)-i)*ps[k]));adjusted[k]=current
    return adjusted
