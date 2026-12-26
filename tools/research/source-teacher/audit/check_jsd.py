"""Recompute one device decision directly from the full FP32 logit dumps using an independent summation."""
import argparse,hashlib,json,math,struct
from pathlib import Path
def read(p):return json.loads(p.read_text())
def probabilities(p):
    b=p.read_bytes()
    assert len(b)==4*128256
    vals=[x for x, in struct.iter_unpack('<f',b)]
    assert all(math.isfinite(x) for x in vals)
    mx=max(vals); top=vals.index(mx)
    ex=[math.exp(x-mx) for x in vals];denom=math.fsum(ex)
    return [x/denom for x in ex],top,hashlib.sha256(b).hexdigest()
def verify(folder):
    p,ti,ph=probabilities(folder/'audit-student.f32');q,tj,qh=probabilities(folder/'audit-source.f32')
    # Entropy difference provides an independent formula for equal-weight JSD in nats.
    ent=lambda a:-math.fsum(v*math.log(v) for v in a if v>0)
    jsd=ent([(a+b)/2 for a,b in zip(p,q)])-(ent(p)+ent(q))/2
    records=[json.loads(x) for x in (folder/'positions.jsonl').read_text().splitlines()]
    candidates=[x for x in records if x['arm']=='jsd' and x['pos']==0 and x['student_logits_sha256']==ph and x['source_logits_sha256']==qh]
    assert candidates
    v=candidates[0];assert ti==v['student_top'] and tj==v['source_top']
    assert abs(jsd-v['jsd'])<1e-10,(jsd,v['jsd'])
    return dict(id=v['id'],pos=v['pos'],student_top=ti,source_top=tj,jsd_from_logits_nats=jsd,jsd_from_java_nats=v['jsd'],absolute_difference=abs(jsd-v['jsd']),vocabulary=len(q),student_sha256=ph,source_sha256=qh)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);ap.add_argument('result',type=Path);args=ap.parse_args();args.result.write_text(json.dumps(verify(args.folder),indent=2)+'\n')
