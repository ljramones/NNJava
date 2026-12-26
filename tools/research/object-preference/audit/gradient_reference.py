"""Finite difference of the whole-object preference directly on a tree of frozen-prefix logits."""
import json
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def paths(side):
    # 0 is shared within the objects, tokens 1 and 2 distinguish them. Both end on token 3.
    a=(0,1,3);b=(0,2,0,3)
    return (a,b) if side==0 else (b,a)
def evaluate(z):
    grad={k:[0.0]*4 for k in z}; total=0.0
    for side in (0,1):
        scores=[];ds=[]
        for seq in paths(side):
            score=0.;contrib={}
            for i,token in enumerate(seq):
                key=side,seq[:i];v=z[key];off=max(v);ex=[math.exp(a-off) for a in v];den=sum(ex)
                score+=v[token]-off-math.log(den)
                contrib[key]=[(j==token)-x/den for j,x in enumerate(ex)]
            scores.append(score);ds.append(contrib)
        m=scores[0]-scores[1]
        total+=math.log1p(math.exp(-m))/2
        for sign,branch in zip((-1,1),ds):
            mult=sign/(2*(1+math.exp(m)))
            for k,g in branch.items():
                for j,x in enumerate(g):grad[k][j]+=mult*x
    return total,grad
def main():
    z={}
    for side in (0,1):
        for string in paths(side):
            for i in range(len(string)):
                z[side,string[:i]]=[math.sin(j+.32*(sum(string[:i])+side+i)) for j in range(4)]
    loss,g=evaluate(z);errs=[];eps=1e-5
    for k in z:
        for j in range(4):
            z[k][j]+=eps;hi=evaluate(z)[0];z[k][j]-=2*eps;lo=evaluate(z)[0];z[k][j]+=eps
            errs.append(abs((hi-lo)/(2*eps)-g[k][j]))
    assert max(errs)<1e-8 and all(abs(v)<1e-12 for s in (0,1) for v in g[s,()])
    result=dict(loss=loss,dimensions=len(errs),max_absolute_error=max(errs),first_shared_token_gradient_cancels=True,
                scope='Independent end-to-end continuation-tree derivative with shared tokens, unequal lengths and the same boundary; production adapter test is separate.')
    (ROOT/'audit/reference-gradient.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':main()
