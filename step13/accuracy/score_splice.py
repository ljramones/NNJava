"""Characterize the complete-logit effect of replacing one full native prefix boundary."""
import argparse,csv,sys
from pathlib import Path
from score_panel import table,digest
from trace_scores import load_metric,TARGET
p=argparse.ArgumentParser()
for k in ('root','step12','intervene','out'):p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.step12/'step10'))
from score import logits
rows=[]
for doc,target in TARGET.items():
    for pos in (63,target):
        fn=f'logits-{pos}.f32';native=a.root/'native-all'/doc/fn;orig=a.root/'nn-all'/doc/'packed'/fn
        x=logits(native)[0];top=sorted(range(len(x)),key=x.__getitem__,reverse=True)[:2]
        base=load_metric(native,orig);base_kl=base['kl_ref_candidate_nats']
        modes=sorted((a.intervene/doc).iterdir(),key=lambda q:int(q.name[1:]) if q.name.startswith('L') else 100)
        for d in [None,*modes]:
            candidate=d/fn if d else orig
            y=logits(candidate)[0];s=load_metric(native,candidate)
            rows.append(dict(document=doc,position=pos,role=('stock' if d is None else d.name),
                             native_top2_margin=x[top[0]]-x[top[1]],candidate_signed_margin=y[top[0]]-y[top[1]],
                             kl_ratio_to_stock=s['kl_ref_candidate_nats']/base_kl if base_kl else None,
                             **s))
a.out.parent.mkdir(parents=True,exist_ok=True);table(a.out,rows)
