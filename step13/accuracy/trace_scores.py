"""Verify layer observation fidelity, recompute RMSNorm, and apply the same vocabulary head to both engines."""
import argparse,csv,json,math,os,struct,subprocess,sys
from pathlib import Path
from score_panel import table,digest,write
TARGET={'legal':388,'technical':102}
def vec(p,fmt):
    n=p.stat().st_size//struct.calcsize(fmt)
    x=struct.unpack('<'+str(n)+fmt,p.read_bytes())
    if not all(map(math.isfinite,x)):raise ValueError('non-finite vector '+str(p))
    return x
def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def distance(x,y):
    assert len(x)==len(y)
    s=math.fsum(a*a for a in x);t=math.fsum(b*b for b in y);diff=math.fsum((a-b)**2 for a,b in zip(x,y));dot=math.fsum(a*b for a,b in zip(x,y))
    return dict(relative_l2=math.sqrt(diff/s) if s else 0,rmse=math.sqrt(diff/len(x)), max_abs=max(abs(b-a) for a,b in zip(x,y)),reference_rms=math.sqrt(s/len(x)),candidate_rms=math.sqrt(t/len(x)),cosine=dot/math.sqrt(s*t) if s*t else 1)
def normalized(x,gamma,eps):
    assert len(x)==len(gamma)==4096 and eps>0
    s=f32(0)
    for v in x:s=f32(s+f32(v*v))
    inv=f32(1.0/f32(math.sqrt(f32(f32(s/len(x))+f32(eps)))))
    return tuple(f32(f32(v*inv)*g) for v,g in zip(x,gamma))
def load_metric(ref,cand):
    from score import logits,metrics
    x,h=logits(ref);y,k=logits(cand);return dict(reference_hash=h,candidate_hash=k,**metrics(x,y))
def main():
    p=argparse.ArgumentParser()
    for k in ('root','step12','model','head','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.step12/'step10'));a.out.mkdir(parents=True,exist_ok=True)
    root=a.root; nn=root/'nn-trace';lc=root/'native-trace'
    checks=[]; profiles=[]; norms=[];sc=[]
    eps=float((nn/'epsilon.txt').read_text());gamma=vec(nn/'output_norm.f32','f')
    for doc,target in TARGET.items():
        for pos in (63,target):
            for arm,base,old in [('packed',nn,root/'nn-all'/doc/'packed'),('native',lc,root/'native-all'/doc)]:
                vals={k:digest((old if k=='baseline' else (base/doc/k))/f'logits-{pos}.f32') for k in ('ordinary','trace','baseline')}
                checks.append(dict(document=doc,position=pos,arm=arm,**vals,identical=len(set(vals.values()))==1))
    table(a.out/'controls.csv',checks)
    # A changed observer output is reported explicitly, never passed off as an ordinary measurement.
    if not all(c['identical'] for c in checks):
        for c in checks:
            arm=nn if c['arm']=='packed' else lc; f='logits-'+str(c['position'])+'.f32'
            c.update(load_metric(arm/c['document']/'ordinary'/f,arm/c['document']/'trace'/f))
        table(a.out/'observer-perturbations.csv',checks)
        raise ValueError('observer changed ordinary output; narrow observations before causal inference')
    for doc,target in TARGET.items():
        for pos in (63,target):
            names={f.name.removesuffix('.f16').split('.',1)[1] for f in (nn/doc/'trace').glob(f'{pos}.*.f16')}
            for name in sorted(names):
                nr=lc/doc/'trace'/f'{pos}.{name}.f32'
                if not nr.is_file():continue
                n=vec(nr,'f');j=vec(nn/doc/'trace'/f'{pos}.{name}.f16','e')
                profiles.append(dict(document=doc,position=pos,role=name,elements=len(n),**distance(n,j)))
            for arm,base,fmt in [('native',lc,'f'),('packed',nn,'e')]:
                suf='f32' if arm=='native' else 'f16'
                raw=vec(base/doc/'trace'/f'{pos}.l_out-31.{suf}',fmt)
                now=normalized(raw,gamma,eps); obs=vec(base/doc/'trace'/f'{pos}.result_norm.{suf}',fmt)
                norms.append(dict(document=doc,position=pos,arm=arm,**distance(now,obs)))
                group='passing' if pos==63 else 'failed';inp=a.out/group/'inputs';inp.mkdir(parents=True,exist_ok=True)
                (inp/f'{doc}-{arm}.f32').write_bytes(struct.pack('<4096f',*now))
    table(a.out/'layer-space.csv',profiles);table(a.out/'normalization.csv',norms)
    for group in ('passing','failed'):
        inp=a.out/group/'inputs';out=a.out/group/'common-head'
        subprocess.run([a.head,a.model,inp,out],check=True)
        for doc,target in TARGET.items():
            pos=63 if group=='passing' else target; filename=f'logits-{pos}.f32'
            files={'native':lc/doc/'ordinary'/filename,'packed':nn/doc/'ordinary'/filename,
                   'common-native':out/f'{doc}-native.f32','common-packed':out/f'{doc}-packed.f32'}
            for x,y in [('native','packed'),('common-native','common-packed'),('native','common-native'),('packed','common-packed')]:
                sc.append(dict(document=doc,position=pos,reference=x,candidate=y,**load_metric(files[x],files[y])))
    table(a.out/'head-comparisons.csv',sc)
    write(a.out/'receipt.json',dict(model=a.model.name,head=digest(a.head),epsilon=eps,learned_norm_weight_sha256=digest(nn/'output_norm.f32'),captured_layer_rows=len(profiles),closed_controls=len(checks),max_normalizer_rmse=max(r['rmse'] for r in norms)))
if __name__=='__main__':main()
