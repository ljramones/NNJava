"""Recover pre-normalization direction, up to arithmetic rounding, from archived normalized vectors and GGUF gamma."""
from pathlib import Path
import sys,struct,math,json
from trace_scores import vec
from score_panel import table,digest
def length(x):return math.sqrt(math.fsum(v*v for v in x))
root,out=map(Path,sys.argv[1:])
gamma=vec(out/'learned-gain.f32','f')
assert len(gamma)==4096 and all(math.isfinite(x) and x!=0 for x in gamma)
rows=[]
for doc,pos in [('legal',388),('technical',102)]:
    n=vec(root/(doc+'-native.f32'),'f');j=vec(root/(doc+'-packed.f16'),'e')
    a=[v/g for v,g in zip(n,gamma)];b=[v/g for v,g in zip(j,gamma)]
    an=length(a);bn=length(b)
    unit_distance=length([x/an-y/bn for x,y in zip(a,b)])
    delta=[]
    for x,g in zip(j,gamma):
        # Conservatively bound half an adjacent binary16 ULP, including at zero and subnormal inputs.
        u=struct.unpack('<H',struct.pack('<e',abs(x)))[0]
        nextval=struct.unpack('<e',struct.pack('<H',u+1))[0]
        delta.append(.5*(nextval-abs(x))/abs(g))
    rad=length(delta)
    cap=2*rad/bn
    rows.append(dict(document=doc,position=pos,unit_chord_distance=unit_distance,angle_degrees=math.degrees(2*math.asin(unit_distance/2)),output_half_rounding_unit_chord_upper=cap,residual_direction_lower_bound_after_half_rounding=unit_distance-cap,
                     minimum_abs_gamma=min(map(abs,gamma)),maximum_abs_gamma=max(map(abs,gamma)),gamma_sha256=digest(out/'learned-gain.f32')))
table(out/'directions.csv',rows)
