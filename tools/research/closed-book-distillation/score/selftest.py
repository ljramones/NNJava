"""End-to-end sealed-score test using invented placeholders and both orders."""
import tempfile
import json
from pathlib import Path
from analysis import lines,prepare,grade,report,ARMS
from statistics27 import summarize,holm
from parse import selftest
from fractions import Fraction
selftest()
assert holm({'a':.01,'b':.02,'c':.2})=={'a':.03,'b':.04,'c':.2}
for delta,pv in (([1]*8,2/256),([0]*8,1),([1,-1]*4,1)):
    d={str(i):Fraction(x,3) for i,x in enumerate(delta)};fam={k:str(int(k)//2) for k in d}
    assert summarize(sorted(d),d,fam)['exact_two_sided_p']==pv
with tempfile.TemporaryDirectory() as z:
    root=Path(z)
    keys={'reserved':[],'late':[],'retention':[]};preds={a:[] for a in ARMS}
    retq=[]
    for j in range(12):
        for panel in ('reserved','late'):
            for v in range(2):
                w=('red','blue')[v];id=f'{panel}-{j}-{v}'
                row=dict(id=id,family=str(j//2),document_pair=str(j),side=v,wording=0,task='two' if panel=='late' else 'color')
                if panel=='reserved':row['answer']=w
                else:
                    row.update(fields=[dict(type='obj',answer='oak',choices=['oak','elm'],position_tag='early'),dict(type='color',choices=['red','blue'],answer=w,position_tag='late')],changed_field=1)
                keys[panel].append(row)
                for a in ARMS:
                    answer=(('oak with ' if panel=='late' else '')+w) if a=='adaptive' else ('oak with ' if panel=='late' else '')+'red'
                    preds[a].append(dict(id=id,generated=answer))
    for i,c,a in [(0,'count','2'),(1,'word-order','name')]:
        id='ret'+str(i);keys['retention'].append(dict(id=id,category=c,answer=a));retq.append(dict(id=id,question='Synthetic?'))
        for arm in ARMS:preds[arm].append(dict(id=id,generated='7' if arm=='adaptive' and i==0 else a))
    for p,r in keys.items():lines(root/(p+'-keys.jsonl'),r)
    paths={a:root/(a+'.jsonl') for a in ARMS}
    for a,p in paths.items():lines(p,preds[a])
    lines(root/'queries',retq)
    out=root/'out';prepare(root,paths,out);grade(out)
    (root/'cost').write_text('{"equal_budgets":true}')
    report(root,out,root/'queries',root/'cost')
    d=json.loads((out/'decision.json').read_text())
    assert d['advance_larger_training'] and d['prefer_adaptive'] and d['retention_losses']['adaptive']==1
    s=json.loads((out/'scores.json').read_text());assert s['parent']['late']['two_field_correct_first_wrong_second']==12
print('Synthetic end-to-end score, document inference, retention transitions and promotion tests passed')
