"""Quantify which part of a layer's observed output difference is already explained by its observed inputs."""
import argparse,math,os,struct,subprocess
from pathlib import Path
from trace_scores import TARGET,vec
from score_panel import table,rows,digest,write
def norm(x):return math.sqrt(math.fsum(v*v for v in x))
def main():
    p=argparse.ArgumentParser()
    for s in ['model','bin','root','out']:p.add_argument('--'+s,type=Path,required=True)
    p.add_argument('--layers',nargs='+',type=int,required=True);a=p.parse_args()
    assert all(0<=x<32 for x in a.layers) and len(set(a.layers))==len(a.layers)
    a.out.mkdir(parents=True,exist_ok=True);inp=a.out/'inputs';out=a.out/'computed'
    for doc,x in TARGET.items():
        for pos in [63,x]:
            nr=a.root/'native-trace'/doc/'trace';nn=a.root/'nn-trace'/doc/'trace'
            both={f.name[len(str(pos))+1:-4] for f in nr.glob(f'{pos}.*.f32')}&{f.name[len(str(pos))+1:-4] for f in nn.glob(f'{pos}.*.f16')}
            for role in both:
                for arm,d,fmt in [('native',nr,'f'),('packed',nn,'e')]:
                    group=inp/f'{doc}-{pos}-{arm}';group.mkdir(parents=True,exist_ok=True)
                    suffix='f32' if fmt=='f' else 'f16';values=vec(d/f'{pos}.{role}.{suffix}',fmt)
                    (group/(role+'.f32')).write_bytes(struct.pack('<'+str(len(values))+'f',*values))
    subprocess.run([a.bin,a.model,inp,out,*map(str,a.layers)],check=True)
    rr=[]
    for doc,target in TARGET.items():
        for pos in [63,target]:
            name=f'{doc}-{pos}-';native=out/(name+'native');packed=out/(name+'packed')
            for f in sorted(native.glob('*.f32')):
                A=vec(inp/(name+'native')/f.name,'f');B=vec(inp/(name+'packed')/f.name,'f')
                C=vec(f,'f');D=vec(packed/f.name,'f')
                measured=[b-a for a,b in zip(A,B)];up=[d-c for c,d in zip(C,D)]
                op=[m-u for m,u in zip(measured,up)];total=norm(measured);dot=math.fsum(v*w for v,w in zip(op,measured))
                rr.append(dict(document=doc,position=pos,stage=f.stem,relative_output_l2=total/norm(A),
                    local_l2_over_native_output=norm(op)/norm(A),local_l2_over_observed_difference=norm(op)/total if total else None,
                    local_signed_projection_share=dot/(total**2) if total else None,
                    native_operator_error_relative=norm([a-c for a,c in zip(A,C)])/norm(A),
                    packed_operator_error_relative=norm([b-d for b,d in zip(B,D)])/norm(A)))
    table(a.out/'local-errors.csv',rr);write(a.out/'receipt.json',dict(layers=a.layers,binary=digest(a.bin),rows=len(rr)))
if __name__=='__main__':main()
