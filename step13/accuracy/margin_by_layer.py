"""Read the two failed native token margins through the same final-norm/head direction at each observed residual."""
from pathlib import Path
import sys,math
from trace_scores import vec,TARGET
from score_panel import table
root,weights,out=map(Path,sys.argv[1:]);rr=[]
for doc,pos in TARGET.items():
    first,second=(374,33511) if doc=='legal' else (220,578)
    w1=vec(weights/f'{first}.f32','f');w2=vec(weights/f'{second}.f32','f')
    gamma=vec(root/'nn-trace/output_norm.f32','f');eps=float((root/'nn-trace/epsilon.txt').read_text())
    rawdir=[(root/'native-trace'/doc/'trace','f32','f'),(root/'nn-trace'/doc/'trace','f16','e')]
    direction=[(i-j)*g for i,j,g in zip(w1,w2,gamma)]
    stages=['embd',*(s for i in range(32) for s in [f'ffn_inp-{i}',f'l_out-{i}'])]
    for s in stages:
        arms=[]
        for base,suf,fmt in rawdir:
            r=vec(base/f'{pos}.{s}.{suf}',fmt);inv=1/math.sqrt(math.fsum(x*x for x in r)/len(r)+eps)
            arms.append(math.fsum(x*y for x,y in zip(r,direction))*inv)
        rr.append(dict(document=doc,position=pos,role=s,native_margin=arms[0],nn_margin=arms[1],delta=arms[1]-arms[0]))
table(out,rr)
